//! Unigram / `SentencePiece` Tokenizer implementation with `PopcountTrie`-accelerated
//! single-pass Viterbi DP, `AddedTokenIndex` splitting, and zero-allocation workspace reuse.

use std::{collections::HashSet, path::Path};

use flm_common::{Error, Result};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    MetaspaceRule, PreTokenizerConfig, PrependScheme,
    added_tokens::AddedTokenIndex,
    arena::TokenByteArena,
    bpe_constants::{filenames, json_keys, parse_eos_token_ids_from_json},
    config::TokenizerConfig,
    json_io,
    normalizer::Normalizer,
    special_tokens::{ResolvedSpecialTokens, SpecialTokenResolver},
    trie::PopcountTrie,
};

/// Value of `model.type` in a `tokenizer.json` that this tokenizer can load.
pub const MODEL_TYPE: &str = "Unigram";

/// `SentencePiece` whitespace replacement character (U+2581 ' ').
pub const SPIECE_UNDERLINE: char = '\u{2581}';
/// Standard ASCII space character.
pub const ASCII_SPACE_CHAR: char = ' ';
/// Default score assigned to special/added tokens that lack a unigram log-probability.
pub(crate) const ADDED_TOKEN_DEFAULT_SCORE: f64 = 0.0;
/// Tuple index of the token piece string in a Unigram `vocab` array entry.
const VOCAB_PIECE_INDEX: usize = 0;
/// Tuple index of the log-probability score in a Unigram `vocab` array entry.
const VOCAB_SCORE_INDEX: usize = 1;
/// Required length of a `[piece, score]` pair in a Unigram `vocab` array entry.
const VOCAB_PAIR_LEN: usize = 2;
/// Maximum bytes needed to encode a single UTF-8 scalar value.
pub(crate) const UTF8_CHAR_MAX_BYTES: usize = 4;
/// Prefix of a `SentencePiece` byte-fallback token (`<0xHH>`).
pub(crate) const BYTE_TOKEN_PREFIX: &str = "<0x";
/// Suffix of a `SentencePiece` byte-fallback token (`<0xHH>`).
pub(crate) const BYTE_TOKEN_SUFFIX: &str = ">";
/// Number of hexadecimal digits in a byte-fallback token (`HH`).
pub(crate) const BYTE_HEX_DIGITS: usize = 2;
/// Hexadecimal radix for parsing byte-fallback tokens.
pub(crate) const HEX_RADIX: u32 = 16;
/// Sentinel backpointer offset indicating no incoming Viterbi edge.
pub(crate) const NO_BACKPTR: u32 = u32::MAX;

/// Strongly typed Unigram piece score in `f32`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PieceScore(pub f32);

impl PieceScore {
    /// Zero/default score for added tokens.
    pub const ZERO: Self = Self(0.0);

    /// Convert an `f64` score into a validated finite `PieceScore(f32)`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `val` is non-finite or out of `f32` representable range.
    pub fn try_from_f64(val: f64) -> Result<Self> {
        if !val.is_finite() {
            return Err(Error::Config(format!("Unigram score {val} is not finite")));
        }
        let score_f32 = f64_to_f32_score(val);
        if !score_f32.is_finite() {
            return Err(Error::Config(format!(
                "Unigram score {val} overflows f32 range"
            )));
        }
        Ok(Self(score_f32))
    }

    /// Return the raw `f32` score.
    #[must_use]
    #[inline]
    pub const fn as_f32(self) -> f32 {
        self.0
    }
}

/// Unigram vocabulary entry: string piece and its unigram score (log-probability).
#[derive(Debug, Clone)]
pub struct VocabEntry {
    /// Token piece string.
    pub piece: String,
    /// Unigram log-probability score.
    pub score: f64,
    /// Unique token ID.
    pub id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmbeddedSpiece {
    Absent,
    Present,
}

fn f64_to_f32_score(val: f64) -> f32 {
    let bits = val.to_bits();
    let sign_bit = u32::from((bits >> 63) != 0) << 31;
    let [eb0, eb1, ..] = ((bits >> 52) & 0x7FF).to_le_bytes();
    let exp_f64 = i32::from(u16::from_le_bytes([eb0, eb1]));
    let mant_f64 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp_f64 == 0 {
        return f32::from_bits(sign_bit);
    }
    if exp_f64 == 0x7FF {
        return if mant_f64 == 0 {
            f32::from_bits(sign_bit | 0x7F80_0000)
        } else {
            f32::NAN
        };
    }
    let exp_f32 = exp_f64 - 1023 + 127;
    if exp_f32 >= 0xFF {
        return f32::from_bits(sign_bit | 0x7F80_0000);
    }
    if exp_f32 <= 0 {
        return f32::from_bits(sign_bit);
    }
    let [s0, s1, s2, s3, ..] = (mant_f64 >> 29).to_le_bytes();
    let shifted = u32::from_le_bytes([s0, s1, s2, s3]);
    let rem = mant_f64 & ((1u64 << 29) - 1);
    let half = 1u64 << 28;
    let round_up = u32::from(rem > half || (rem == half && (shifted & 1) != 0));
    let [x0, x1, x2, x3] = exp_f32.to_le_bytes();
    let exp_bits = u32::from_le_bytes([x0, x1, x2, x3]) << 23;
    f32::from_bits(sign_bit | (exp_bits + shifted + round_up))
}

/// Unigram/`SentencePiece` Tokenizer for Llama, Mistral, Gemma, and `DeepSeek`.
#[derive(Debug, Clone)]
pub struct UnigramTokenizer {
    /// Fast direct lookup table from token ID to its raw UTF-8 byte representation.
    pub(crate) id_to_bytes: TokenByteArena,
    /// Flat 256-bit `PopcountTrie` for single-pass Viterbi prefix matching and token lookup.
    pub(crate) trie: PopcountTrie,
    /// Number of vocabulary entries.
    pub(crate) vocab_size: usize,
    /// Added tokens index for bypassing `SentencePiece` normalization on special tokens.
    pub(crate) added_tokens: AddedTokenIndex,
    /// Optional typed normalizer.
    pub normalizer: Option<Normalizer>,
    /// Minimum score used for penalty.
    pub(crate) min_score: f64,
    /// End-of-sequence token ID.
    pub eos_token: Option<u32>,
    /// All recognized EOS token IDs.
    pub eos_tokens: Vec<u32>,
    /// Beginning-of-sequence token ID.
    pub bos_token: Option<u32>,
    /// Padding token ID.
    pub pad_token: Option<u32>,
    /// Unknown token ID.
    pub unk_token: Option<u32>,
    /// Set of all special token IDs.
    pub special_tokens: HashSet<u32>,
    /// Set of non-special user-defined added token IDs (e.g. GGUF `USER_DEFINED` tokens).
    pub(crate) user_defined_tokens: HashSet<u32>,
    /// Whether byte fallback (`<0xHH>`) is enabled.
    pub byte_fallback: bool,
    /// Whether to prepend BOS token when encoding with `add_special`.
    pub add_bos_token: bool,
    /// Whether to append EOS token when encoding with `add_special`.
    pub add_eos_token: bool,
    /// Where a `SentencePiece` dummy space prefix (`▁`) is put in front of text.
    pub prepend_scheme: PrependScheme,
    /// Whether any vocabulary piece contains `SPIECE_UNDERLINE` at byte offset > 0.
    pub(crate) embedded_spiece: EmbeddedSpiece,
    /// Maximum score across all non-bracketed regular vocabulary entries.
    pub(crate) max_regular_score: f64,
}

impl UnigramTokenizer {
    /// Create a Unigram tokenizer from raw vocabulary entries.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `entries` is empty or any entry score is non-finite.
    pub fn from_entries(
        entries: impl AsRef<[VocabEntry]>,
        unk_token: Option<u32>,
        byte_fallback: bool,
    ) -> Result<Self> {
        let entries = entries.as_ref();
        if entries.is_empty() {
            return Err(Error::Config(
                "Unigram vocabulary entries cannot be empty".to_owned(),
            ));
        }

        let mut min_score = f64::INFINITY;
        let mut max_id = 0u32;
        let mut max_regular_score = f64::NEG_INFINITY;
        let mut embedded_spiece = EmbeddedSpiece::Absent;
        let mut added_list = Vec::new();
        let mut trie_entries = Vec::with_capacity(entries.len());
        let mut arena_rows = Vec::with_capacity(entries.len());

        for entry in entries {
            let piece_score = PieceScore::try_from_f64(entry.score)?;
            if entry.score < min_score {
                min_score = entry.score;
            }
            if entry.id > max_id {
                max_id = entry.id;
            }
            let is_bracketed = (entry.piece.starts_with('<') && entry.piece.ends_with('>'))
                || (entry.piece.starts_with("<|") && entry.piece.ends_with("|>"));
            if !is_bracketed && entry.score > max_regular_score {
                max_regular_score = entry.score;
            }
            if is_bracketed {
                added_list.push((entry.piece.clone(), entry.id));
            }
            if let Some(pos) = entry.piece.find(SPIECE_UNDERLINE)
                && pos > 0
            {
                embedded_spiece = EmbeddedSpiece::Present;
            }
            trie_entries.push((
                entry.piece.as_bytes().to_vec(),
                entry.id,
                piece_score.as_f32(),
            ));
            arena_rows.push((entry.id, entry.piece.as_bytes().to_vec()));
        }

        if !min_score.is_finite() {
            return Err(Error::Config(
                "Unigram vocabulary contains no valid finite scores".to_owned(),
            ));
        }

        let vocab_len = usize::try_from(max_id)
            .map_err(|e| Error::Config(format!("max_id exceeds usize: {e}")))?
            .saturating_add(1)
            .max(entries.len());
        let id_to_bytes = TokenByteArena::from_rows(arena_rows, vocab_len)?;
        let trie = PopcountTrie::build(trie_entries);
        let added_tokens = AddedTokenIndex::new(added_list);

        Ok(Self {
            id_to_bytes,
            trie,
            vocab_size: vocab_len,
            added_tokens,
            normalizer: None,
            min_score,
            eos_token: None,
            eos_tokens: Vec::new(),
            bos_token: None,
            pad_token: None,
            unk_token,
            special_tokens: HashSet::new(),
            user_defined_tokens: HashSet::new(),
            byte_fallback,
            add_bos_token: true,
            add_eos_token: false,
            prepend_scheme: PrependScheme::First,
            embedded_spiece,
            max_regular_score,
        })
    }

    /// Minimum score across all vocabulary entries.
    #[must_use]
    pub const fn min_score(&self) -> f64 {
        self.min_score
    }

    /// Maximum score across all non-bracketed regular vocabulary entries.
    #[must_use]
    pub const fn max_regular_score(&self) -> f64 {
        self.max_regular_score
    }

    /// Whether any vocabulary piece contains `SPIECE_UNDERLINE` at byte offset > 0.
    #[must_use]
    pub const fn has_embedded_spiece(&self) -> bool {
        matches!(self.embedded_spiece, EmbeddedSpiece::Present)
    }

    /// Load tokenizer from a directory containing `tokenizer.json` and optional `tokenizer_config.json`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `tokenizer.json` is missing or invalid.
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

    /// Create a dummy unigram tokenizer with basic ASCII and common words for testing.
    #[must_use]
    pub fn dummy() -> Self {
        let mut entries = vec![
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
        ];
        let mut next_id = 3_u32;
        for b in 0u8..=127 {
            let ch = b as char;
            entries.push(VocabEntry {
                piece: ch.to_string(),
                score: -5.0,
                id: next_id,
            });
            next_id += 1;
        }
        for word in [
            "The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "Hello",
            "world", " Special",
        ] {
            entries.push(VocabEntry {
                piece: word.to_owned(),
                score: -2.0,
                id: next_id,
            });
            next_id += 1;
        }
        while next_id < crate::bpe_constants::mock_tokens::MOCK_VOCAB_SIZE {
            entries.push(VocabEntry {
                piece: format!("<mock_{next_id}>"),
                score: -5.0,
                id: next_id,
            });
            next_id += 1;
        }
        let mut added_list = Vec::new();
        let mut trie_entries = Vec::with_capacity(entries.len());
        let mut seq_rows = Vec::with_capacity(entries.len());
        for entry in &entries {
            if entry.piece.starts_with('<') && entry.piece.ends_with('>') {
                added_list.push((entry.piece.clone(), entry.id));
            }
            let bytes = entry.piece.as_bytes().to_vec();
            trie_entries.push((bytes.clone(), entry.id, f64_to_f32_score(entry.score)));
            seq_rows.push(bytes);
        }
        let vocab_size = seq_rows.len();
        Self {
            id_to_bytes: TokenByteArena::from_sequential_rows(&seq_rows),
            trie: PopcountTrie::build(trie_entries),
            vocab_size,
            added_tokens: AddedTokenIndex::new(added_list),
            normalizer: None,
            min_score: -5.0,
            eos_token: Some(2),
            eos_tokens: vec![2],
            bos_token: Some(1),
            pad_token: None,
            unk_token: Some(0),
            special_tokens: HashSet::new(),
            user_defined_tokens: HashSet::new(),
            byte_fallback: true,
            add_bos_token: true,
            add_eos_token: false,
            prepend_scheme: PrependScheme::First,
            embedded_spiece: EmbeddedSpiece::Absent,
            max_regular_score: -2.0,
        }
    }

    /// Build a tokenizer from an already parsed `tokenizer.json`, applying companion config files in `dir`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the tokenizer JSON or companion file is invalid.
    pub(crate) fn from_json_in_dir(json: &Value, dir: &Path) -> Result<Self> {
        Self::from_json_and_resolver(json, |vocab, specials| {
            SpecialTokenResolver::resolve_from_dir(vocab, dir, specials)
        })
    }

    /// Load a Unigram tokenizer from `tokenizer.json` and optional `tokenizer_config.json`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if file cannot be read or parsed.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        if path.is_dir() {
            return Self::from_directory(path);
        }

        let json = json_io::read_json(path)?;
        let parent_dir = path.parent().ok_or_else(|| {
            Error::Config(format!(
                "Cannot determine parent directory of path: {}",
                path.display()
            ))
        })?;
        Self::from_json_in_dir(&json, parent_dir)
    }

    /// Construct from a parsed `tokenizer.json` serde value.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if model schema is invalid or no EOS token is resolvable.
    pub fn from_json(json: &Value) -> Result<Self> {
        Self::from_json_and_resolver(json, |vocab, specials| {
            SpecialTokenResolver::resolve_without_dir(vocab, specials)
        })
    }

    /// Construct from raw `tokenizer.json` UTF-8 bytes.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `bytes` cannot be parsed or model schema is invalid.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let json: Value = serde_json::from_slice(bytes).map_err(|err| {
            Error::Config(format!("Failed parsing Unigram tokenizer JSON: {err}"))
        })?;
        Self::from_json(&json)
    }

    fn from_json_and_resolver<F>(json: &Value, resolve_fn: F) -> Result<Self>
    where
        F: FnOnce(&PopcountTrie, &HashSet<u32>) -> Result<ResolvedSpecialTokens>,
    {
        let model = json
            .get(json_keys::MODEL)
            .ok_or_else(|| Error::Config("Missing 'model' object in tokenizer.json".to_owned()))?;

        let unk_id = Self::parse_unigram_unk_id(model)?;
        let byte_fallback = Self::parse_unigram_byte_fallback(model)?;
        let mut entries = Self::parse_unigram_vocab_entries(model)?;
        let special_tokens = Self::parse_unigram_added_tokens(json, &mut entries)?;

        let mut tok = Self::from_entries(entries, unk_id, byte_fallback)?;
        tok.special_tokens = special_tokens;

        let resolved = resolve_fn(&tok.trie, &tok.special_tokens)?;
        tok.eos_token = Some(resolved.primary_eos);
        tok.eos_tokens = resolved.eos_tokens;
        if let Some(bos) = resolved.bos_token {
            tok.bos_token = Some(bos);
        }
        if let Some(pad) = resolved.pad_token {
            tok.pad_token = Some(pad);
        }
        if let Some(unk) = resolved.unk_token {
            tok.unk_token = Some(unk);
        }
        tok.special_tokens.extend(resolved.special_token_ids);
        if let Some(add_bos) = resolved.add_bos_token {
            tok.add_bos_token = add_bos;
        }
        if let Some(add_eos) = resolved.add_eos_token {
            tok.add_eos_token = add_eos;
        }

        let normalizer = match json.get(json_keys::NORMALIZER) {
            None | Some(Value::Null) => None,
            Some(val) => Some(Normalizer::from_json(val)?),
        };
        tok.normalizer = normalizer;
        if let Some(rule) = Self::declared_metaspace_rule(json)? {
            tok.prepend_scheme = rule.prepend;
        }
        tok.sync_added_tokens();

        Ok(tok)
    }

    /// The `Metaspace` rule in `pre_tokenizer`, if the file declares one.
    fn declared_metaspace_rule(json: &Value) -> Result<Option<MetaspaceRule>> {
        match json.get(json_keys::PRE_TOKENIZER) {
            None | Some(Value::Null) => Ok(None),
            Some(declared) => PreTokenizerConfig::deserialize(declared)
                .map_err(|err| Error::Config(format!("Invalid Unigram pre_tokenizer: {err}")))?
                .metaspace_rule(),
        }
    }

    fn parse_unigram_unk_id(model: &Value) -> Result<Option<u32>> {
        match model.get(json_keys::UNK_ID) {
            None | Some(Value::Null) => Ok(None),
            Some(val) => {
                let id_u64 = val.as_u64().ok_or_else(|| {
                    Error::Config(format!(
                        "Invalid non-integer 'unk_id' in Unigram model: {val}"
                    ))
                })?;
                let id = u32::try_from(id_u64).map_err(|err| {
                    Error::Config(format!("Unigram 'unk_id' {id_u64} exceeds u32: {err}"))
                })?;
                Ok(Some(id))
            }
        }
    }

    fn parse_unigram_byte_fallback(model: &Value) -> Result<bool> {
        match model.get(json_keys::BYTE_FALLBACK) {
            None | Some(Value::Null) => Ok(false),
            Some(val) => val.as_bool().ok_or_else(|| {
                Error::Config(format!(
                    "Invalid non-boolean 'byte_fallback' in Unigram model: {val}"
                ))
            }),
        }
    }

    fn parse_unigram_vocab_entries(model: &Value) -> Result<Vec<VocabEntry>> {
        let vocab_arr = model
            .get(json_keys::VOCAB)
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Config("Missing 'vocab' array in Unigram model".to_owned()))?;

        let mut entries = Vec::with_capacity(vocab_arr.len());
        for (idx, item) in vocab_arr.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|e| Error::Config(format!("Vocab index {idx} exceeds u32: {e}")))?;
            let pair = item.as_array().ok_or_else(|| {
                Error::Config(format!(
                    "Malformed Unigram vocab entry at index {idx} (expected array): {item}"
                ))
            })?;
            if pair.len() < VOCAB_PAIR_LEN {
                return Err(Error::Config(format!(
                    "Malformed Unigram vocab entry at index {idx} (expected [piece, score]): {item}"
                )));
            }
            let piece = pair
                .get(VOCAB_PIECE_INDEX)
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Error::Config(format!(
                        "Missing piece string in Unigram vocab entry at index {idx}: {item}"
                    ))
                })?;
            let score = pair
                .get(VOCAB_SCORE_INDEX)
                .and_then(Value::as_f64)
                .ok_or_else(|| {
                    Error::Config(format!(
                        "Missing or non-numeric score in Unigram vocab entry at index {idx}: {item}"
                    ))
                })?;
            entries.push(VocabEntry {
                piece: piece.to_owned(),
                score,
                id,
            });
        }
        Ok(entries)
    }

    fn parse_unigram_added_tokens(
        json: &Value,
        entries: &mut Vec<VocabEntry>,
    ) -> Result<HashSet<u32>> {
        let mut special_tokens = HashSet::new();
        if let Some(added_val) = json.get(json_keys::ADDED_TOKENS) {
            let added = added_val.as_array().ok_or_else(|| {
                Error::Config(
                    "Invalid non-array 'added_tokens' in Unigram tokenizer JSON".to_owned(),
                )
            })?;
            for item in added {
                let id_u64 = item
                    .get(json_keys::ID)
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        Error::Config(format!("Missing integer 'id' in added_tokens item: {item}"))
                    })?;
                let id = u32::try_from(id_u64).map_err(|err| {
                    Error::Config(format!("Added token id {id_u64} exceeds u32: {err}"))
                })?;
                let content = item
                    .get(json_keys::CONTENT)
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::Config(format!(
                            "Missing string 'content' in added_tokens item: {item}"
                        ))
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
                    special_tokens.insert(id);
                }
                entries.push(VocabEntry {
                    piece: content.to_owned(),
                    score: ADDED_TOKEN_DEFAULT_SCORE,
                    id,
                });
            }
        }
        Ok(special_tokens)
    }

    /// Synchronize all special tokens, bracketed tokens, and added tokens into `self.added_tokens`.
    pub fn sync_added_tokens(&mut self) {
        let mut added_list = Vec::new();
        for idx in 0..self.id_to_bytes.len() {
            let Ok(id) = u32::try_from(idx) else {
                continue;
            };
            let Some(bytes) = self.id_to_bytes.get(id) else {
                continue;
            };
            match std::str::from_utf8(bytes) {
                Ok(token) => {
                    if self.special_tokens.contains(&id)
                        || self.user_defined_tokens.contains(&id)
                        || (token.starts_with('<') && token.ends_with('>'))
                        || (token.starts_with("<|") && token.ends_with("|>"))
                    {
                        added_list.push((token.to_owned(), id));
                    }
                }
                Err(utf8_err) => {
                    tracing::trace!(
                        error = %utf8_err,
                        id,
                        "non-utf8 byte token skipped in added_tokens synchronization"
                    );
                }
            }
        }
        self.added_tokens = AddedTokenIndex::new(added_list);
    }

    /// Attach a typed normalizer to this tokenizer.
    #[must_use]
    pub fn with_normalizer(mut self, normalizer: Normalizer) -> Self {
        self.normalizer = Some(normalizer);
        self
    }

    /// Access the underlying [`PopcountTrie`].
    #[must_use]
    pub const fn trie(&self) -> &PopcountTrie {
        &self.trie
    }

    /// Access the underlying [`AddedTokenIndex`].
    #[must_use]
    pub const fn added_tokens(&self) -> &AddedTokenIndex {
        &self.added_tokens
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

    /// Register an additional EOS token ID.
    pub fn add_eos_token(&mut self, token: u32) {
        if !self.eos_tokens.contains(&token) {
            self.eos_tokens.push(token);
        }
        self.special_tokens.insert(token);
    }

    /// Configure special tokens from [`TokenizerConfig`].
    pub fn apply_config(&mut self, config: &TokenizerConfig) {
        let eos_ids = config.resolve_eos_ids(&self.trie);
        if let Some(&first) = eos_ids.first() {
            self.eos_token = Some(first);
        }
        for id in eos_ids {
            self.special_tokens.insert(id);
            if !self.eos_tokens.contains(&id) {
                self.eos_tokens.push(id);
            }
        }

        if let Some(ref bos_str) = config.bos_token
            && let Some(id) = self.trie.lookup_exact(bos_str.as_bytes())
        {
            self.bos_token = Some(id);
            self.special_tokens.insert(id);
        }
        if let Some(ref pad_str) = config.pad_token
            && let Some(id) = self.trie.lookup_exact(pad_str.as_bytes())
        {
            self.pad_token = Some(id);
            self.special_tokens.insert(id);
        }
        if let Some(ref unk_str) = config.unk_token
            && let Some(id) = self.trie.lookup_exact(unk_str.as_bytes())
        {
            self.unk_token = Some(id);
            self.special_tokens.insert(id);
        }
        if let Some(add_bos) = config.add_bos_token {
            self.add_bos_token = add_bos;
        }
        if let Some(add_eos) = config.add_eos_token {
            self.add_eos_token = add_eos;
        }
        self.sync_added_tokens();
    }

    /// Construct a [`UnigramTokenizer`] from parsed GGUF header metadata supporting
    /// `"llama"`, `"gemma"`, `"gemma2"`, `"gemma3"`, `"gemma4"`, `"spm"`, `"sentencepiece"`,
    /// and `"unigram"` tokenizers.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `tokenizer.ggml.model` is not a Unigram/`SentencePiece`
    /// family or required vocabulary metadata is missing.
    pub fn from_gguf_metadata(meta: &crate::gguf_vocab::GgufTokenizerMetadata) -> Result<Self> {
        use crate::gguf_vocab::{
            GGUF_TOKEN_TYPE_CONTROL, GGUF_TOKEN_TYPE_USER_DEFINED, GgufTokenizerMetadata,
        };

        const GEMMA_BOS_BYTES: &[u8] = b"<bos>";
        const GEMMA_EOS_BYTES: &[u8] = b"<eos>";
        const SPM_BOS_BYTES: &[u8] = b"<s>";
        const SPM_EOS_BYTES: &[u8] = b"</s>";
        const GEMMA4_TURN_END_BYTES: &[u8] = b"<turn|>";
        const GEMMA2_TURN_END_BYTES: &[u8] = b"<end_of_turn>";

        let model = meta.model.as_deref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.model' in GGUF metadata".to_owned())
        })?;
        if !GgufTokenizerMetadata::is_unigram_model(model) {
            return Err(Error::Config(format!(
                "GGUF tokenizer model '{model}' is not a Unigram/SentencePiece/Gemma family"
            )));
        }
        let token_list = meta.tokens.as_ref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.tokens' array in GGUF metadata".to_owned())
        })?;

        let mut entries = Vec::with_capacity(token_list.len());
        let mut special_tokens = HashSet::new();
        let mut user_defined_tokens = HashSet::new();
        for (idx, piece) in token_list.iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|e| Error::Config(format!("GGUF vocab index {idx} exceeds u32: {e}")))?;
            let score = meta
                .scores
                .as_ref()
                .and_then(|s| s.get(idx))
                .map_or(0.0, |&v| f64::from(v));
            if let Some(&ty) = meta.token_types.as_ref().and_then(|t| t.get(idx)) {
                if ty == GGUF_TOKEN_TYPE_CONTROL {
                    special_tokens.insert(id);
                } else if ty == GGUF_TOKEN_TYPE_USER_DEFINED {
                    user_defined_tokens.insert(id);
                }
            }
            entries.push(VocabEntry {
                piece: piece.clone(),
                score,
                id,
            });
        }

        let is_gemma = meta.is_gemma_family();
        let resolved_unk = meta.unk_token_id.or(Some(0));
        let mut tok = Self::from_entries(entries, resolved_unk, true)?;
        let start_token_id = meta
            .bos_token_id
            .or_else(|| tok.trie.lookup_exact(GEMMA_BOS_BYTES))
            .or_else(|| tok.trie.lookup_exact(SPM_BOS_BYTES));
        let end_token_id = meta
            .eos_token_id
            .or_else(|| tok.trie.lookup_exact(GEMMA_EOS_BYTES))
            .or_else(|| tok.trie.lookup_exact(SPM_EOS_BYTES))
            .or(Some(2));
        let mut eos_tokens: Vec<u32> = end_token_id.into_iter().collect();
        for extra_eos in [meta.eot_token_id, meta.eog_token_id].into_iter().flatten() {
            if !eos_tokens.contains(&extra_eos) {
                eos_tokens.push(extra_eos);
            }
            special_tokens.insert(extra_eos);
        }
        if is_gemma {
            for turn_end in [GEMMA4_TURN_END_BYTES, GEMMA2_TURN_END_BYTES] {
                if let Some(tid) = tok.trie.lookup_exact(turn_end) {
                    if !eos_tokens.contains(&tid) {
                        eos_tokens.push(tid);
                    }
                    special_tokens.insert(tid);
                }
            }
        }

        tok.bos_token = start_token_id;
        tok.eos_token = end_token_id;
        tok.eos_tokens = eos_tokens;
        tok.pad_token = meta.pad_token_id;
        tok.unk_token = resolved_unk;
        for sid in [
            start_token_id,
            end_token_id,
            resolved_unk,
            meta.pad_token_id,
        ]
        .into_iter()
        .flatten()
        {
            special_tokens.insert(sid);
        }
        tok.special_tokens = special_tokens;
        tok.user_defined_tokens = user_defined_tokens;
        tok.add_bos_token = meta.add_bos_token != Some(false);
        tok.add_eos_token = meta.add_eos_token == Some(true);
        tok.prepend_scheme = if meta.add_space_prefix.unwrap_or(!is_gemma) {
            PrependScheme::First
        } else {
            PrependScheme::Never
        };
        tok.sync_added_tokens();
        Ok(tok)
    }

    /// Construct a [`UnigramTokenizer`] from raw GGUF v2/v3 bytes containing a Unigram,
    /// `SentencePiece`, or Gemma tokenizer (`"llama"`, `"gemma"`, `"gemma3"`, `"gemma4"`, `"spm"`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if GGUF magic/version is invalid or `tokenizer.ggml.model` is unsupported.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_bytes(bytes)?;
        Self::from_gguf_metadata(&meta)
    }

    /// Stream-load a [`UnigramTokenizer`] from a `.gguf` file on disk without reading
    /// tensor weight payloads into RAM.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if opening, parsing, or construction fails.
    pub fn from_gguf_file(path: impl AsRef<Path>) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_file(path.as_ref())?;
        Self::from_gguf_metadata(&meta)
    }
}
