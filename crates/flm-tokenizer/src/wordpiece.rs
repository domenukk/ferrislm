//! `WordPiece` Tokenizer implementation with `BertTokenizerFast` semantics (`L143.D.1`).
//!
//! Provides:
//! - Lower-casing and Unicode accent stripping per configuration
//! - CJK character splitting (treating each CJK character as a standalone word)
//! - Punctuation and whitespace splitting conforming to BERT basic tokenization
//! - Greedy longest-match vocabulary lookup with `##` prefix continuations
//! - `[UNK]` fallback when a word cannot be decomposed or exceeds `max_input_chars_per_word`
//! - Special tokens (`[CLS]`, `[SEP]`, `[UNK]`, `[PAD]`, `[MASK]`) handling
//! - GGUF metadata parsing for `tokenizer.ggml.model == "bert"`

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    added_tokens::AddedTokenIndex,
    bpe_constants::Tokenizer,
    trie::PopcountTrie,
    workspace::{DecodeOptions, EncodeOptions, EncodeScratch},
};

/// Default unknown token string.
pub const DEFAULT_UNK_TOKEN: &str = "[UNK]";
/// Default classification / begin-of-sequence token string.
pub const DEFAULT_CLS_TOKEN: &str = "[CLS]";
/// Default separator / end-of-sequence token string.
pub const DEFAULT_SEP_TOKEN: &str = "[SEP]";
/// Default padding token string.
pub const DEFAULT_PAD_TOKEN: &str = "[PAD]";
/// Default mask token string.
pub const DEFAULT_MASK_TOKEN: &str = "[MASK]";
/// Default continuing subword prefix.
pub const DEFAULT_CONTINUING_SUBWORD_PREFIX: &str = "##";
/// Default maximum character length per word before immediate `[UNK]` fallback.
pub const DEFAULT_MAX_INPUT_CHARS_PER_WORD: usize = 100;
/// `WordPiece` model architecture identifier in `tokenizer.json`.
pub const MODEL_TYPE_WORDPIECE: &str = "WordPiece";
/// GGUF tokenizer architecture identifier for BERT.
pub const GGUF_TOKENIZER_MODEL_BERT: &str = "bert";

/// GGUF metadata key for tokenizer model family.
pub const GGUF_KEY_TOKENIZER_MODEL: &str = "tokenizer.ggml.model";
/// GGUF metadata key for embedded token strings.
pub const GGUF_KEY_TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";
/// GGUF metadata key for beginning-of-sequence / CLS token ID.
pub const GGUF_KEY_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
/// GGUF metadata key for end-of-sequence / SEP token ID.
pub const GGUF_KEY_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
/// GGUF metadata key for unknown token ID.
pub const GGUF_KEY_UNK_TOKEN_ID: &str = "tokenizer.ggml.unknown_token_id";
/// GGUF metadata key for padding token ID.
pub const GGUF_KEY_PAD_TOKEN_ID: &str = "tokenizer.ggml.padding_token_id";
/// GGUF metadata key for CLS token ID.
pub const GGUF_KEY_CLS_TOKEN_ID: &str = "tokenizer.ggml.cls_token_id";
/// GGUF metadata key for separator token ID (primary spelling).
pub const GGUF_KEY_SEP_TOKEN_ID: &str = "tokenizer.ggml.seperator_token_id";
/// GGUF metadata key for separator token ID (alternate spelling).
pub const GGUF_KEY_SEP_TOKEN_ID_ALT: &str = "tokenizer.ggml.separator_token_id";
/// GGUF metadata key for per-token type array (`3` = CONTROL).
pub const GGUF_KEY_TOKENIZER_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";

/// GGUF `tokenizer.ggml.token_type` value designating a special control token.
const GGUF_TOKEN_TYPE_CONTROL: i32 = 3;
/// Default trie score for unweighted `WordPiece` vocabulary entries.
const DEFAULT_TRIE_SCORE: f32 = 0.0;
/// Initial capacity multiplier when normalizing CJK-padded text into a fresh `String`.
const NORMALIZE_CAPACITY_MULTIPLIER: usize = 2;
/// ASCII space character inserted around CJK codepoints and replacing control whitespace.
const ASCII_SPACE: char = ' ';

/// Configuration options for [`WordPieceTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordPieceConfig {
    /// String identifying out-of-vocabulary tokens (default `"[UNK]"`).
    pub unk_token: String,
    /// Prefix attached to continuing subwords (default `"##"`).
    pub continuing_subword_prefix: String,
    /// Maximum characters in a single word before `[UNK]` fallback (default `100`).
    pub max_input_chars_per_word: usize,
    /// Whether to lowercase all input text.
    pub do_lower_case: bool,
    /// Explicit override for Unicode accent stripping (`None` inherits from `do_lower_case`).
    pub strip_accents: Option<bool>,
    /// Whether to strip control characters and convert whitespace (`\t`, `\n`, `\r`) to spaces.
    pub clean_text: bool,
    /// Whether to pad CJK characters with whitespace so each forms a standalone token.
    pub handle_chinese_chars: bool,
}

impl Default for WordPieceConfig {
    fn default() -> Self {
        Self {
            unk_token: DEFAULT_UNK_TOKEN.to_owned(),
            continuing_subword_prefix: DEFAULT_CONTINUING_SUBWORD_PREFIX.to_owned(),
            max_input_chars_per_word: DEFAULT_MAX_INPUT_CHARS_PER_WORD,
            do_lower_case: true,
            strip_accents: None,
            clean_text: true,
            handle_chinese_chars: true,
        }
    }
}

/// Text normalization options for [`WordPieceTokenizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordPieceNormalization {
    /// Whether to lowercase all input text.
    pub do_lower_case: bool,
    /// Explicit override for Unicode accent stripping.
    pub strip_accents: bool,
    /// Whether to strip control characters and convert whitespace to spaces.
    pub clean_text: bool,
}

/// Bidirectional encoder / BERT `WordPiece` tokenizer (`BertTokenizerFast` parity).
#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab_size: usize,
    root_trie: PopcountTrie,
    cont_trie: PopcountTrie,
    id_to_token: Vec<String>,
    unk_token: String,
    unk_token_id: u32,
    continuing_subword_prefix: String,
    max_input_chars_per_word: usize,
    normalization: WordPieceNormalization,
    handle_chinese_chars: bool,
    cls_token_id: Option<u32>,
    sep_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    mask_token_id: Option<u32>,
    special_token_ids: HashSet<u32>,
    all_eos_token_ids: Vec<u32>,
    added_tokens: AddedTokenIndex,
}

/// Determine whether a Unicode codepoint falls into recognized CJK character blocks.
#[must_use]
pub const fn is_cjk_char(cp: u32) -> bool {
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

/// Determine whether a character is treated as punctuation under BERT tokenization.
#[must_use]
pub const fn is_bert_punctuation(c: char) -> bool {
    let cp = c as u32;
    if matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126) {
        return true;
    }
    matches!(
        cp,
        0x2000..=0x206F
            | 0x2E00..=0x2E7F
            | 0x3000..=0x303F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
            | 0xFE30..=0xFE4F
            | 0xFE50..=0xFE6F
    )
}

const fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
    )
}

const fn is_control_char(c: char) -> bool {
    if c == '\t' || c == '\n' || c == '\r' {
        return false;
    }
    c.is_control()
}

/// Map a precomposed accented character to its base unaccented equivalent.
#[must_use]
pub const fn strip_accent_char(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' | 'ǎ' | 'ǟ' | 'ǡ' | 'ǻ' | 'ȁ' | 'ȃ'
        | 'ȧ' | 'ḁ' | 'ẚ' | 'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ'
        | 'ặ' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' | 'Ǎ' | 'Ǟ' | 'Ǡ' | 'Ǻ' | 'Ȁ' | 'Ȃ'
        | 'Ȧ' | 'Ḁ' | 'Ạ' | 'Ả' | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ' | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ' => {
            'A'
        }
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' | 'ḉ' => 'c',
        'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' | 'Ḉ' => 'C',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' | 'ȅ' | 'ȇ' | 'ȩ' | 'ḙ' | 'ḛ' | 'ḝ'
        | 'ẹ' | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' | 'Ȅ' | 'Ȇ' | 'Ȩ' | 'Ḙ' | 'Ḛ' | 'Ḝ'
        | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ' => 'E',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ǐ' | 'ȉ' | 'ȋ' | 'ḯ' | 'ỉ' | 'ị' => {
            'i'
        }
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'Ǐ' | 'Ȉ' | 'Ȋ' | 'Ḯ' | 'Ỉ' | 'Ị' => {
            'I'
        }
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ǹ' | 'ṅ' | 'ṇ' | 'ṉ' | 'ṋ' => 'n',
        'Ñ' | 'Ń' | 'Ņ' | 'Ň' | 'Ǹ' | 'Ṅ' | 'Ṇ' | 'Ṉ' | 'Ṋ' => 'N',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' | 'ơ' | 'ǒ' | 'ǫ' | 'ǭ' | 'ȍ' | 'ȏ' | 'ȯ'
        | 'ȱ' | 'ṍ' | 'ṏ' | 'ṑ' | 'ṓ' | 'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ớ' | 'ờ'
        | 'ở' | 'ỡ' | 'ợ' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ō' | 'Ŏ' | 'Ő' | 'Ơ' | 'Ǒ' | 'Ǫ' | 'Ǭ' | 'Ȍ' | 'Ȏ' | 'Ȯ'
        | 'Ȱ' | 'Ṍ' | 'Ṏ' | 'Ṑ' | 'Ṓ' | 'Ọ' | 'Ỏ' | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ' | 'Ớ' | 'Ờ'
        | 'Ở' | 'Ỡ' | 'Ợ' => 'O',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' | 'ư' | 'ǔ' | 'ǖ' | 'ǘ' | 'ǚ'
        | 'ǜ' | 'ȕ' | 'ȗ' | 'ṳ' | 'ṵ' | 'ṷ' | 'ṹ' | 'ṻ' | 'ụ' | 'ủ' | 'ứ' | 'ừ' | 'ử' | 'ữ'
        | 'ự' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' | 'Ư' | 'Ǔ' | 'Ǖ' | 'Ǘ' | 'Ǚ'
        | 'Ǜ' | 'Ȕ' | 'Ȗ' | 'Ṳ' | 'Ṵ' | 'Ṷ' | 'Ṹ' | 'Ṻ' | 'Ụ' | 'Ủ' | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ'
        | 'Ự' => 'U',
        'ý' | 'ÿ' | 'ŷ' | 'ȳ' | 'ẏ' | 'ẙ' | 'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
        'Ý' | 'Ÿ' | 'Ŷ' | 'Ȳ' | 'Ẏ' | 'Ỳ' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'Y',
        'ś' | 'ŝ' | 'ş' | 'š' | 'ș' | 'ṡ' | 'ṣ' | 'ṥ' | 'ṧ' | 'ṩ' => 's',
        'Ś' | 'Ŝ' | 'Ş' | 'Š' | 'Ș' | 'Ṡ' | 'Ṣ' | 'Ṥ' | 'Ṧ' | 'Ṩ' => 'S',
        'ź' | 'ż' | 'ž' | 'ẑ' | 'ẓ' | 'ẕ' => 'z',
        'Ź' | 'Ż' | 'Ž' | 'Ẑ' | 'Ẓ' | 'Ẕ' => 'Z',
        'ŕ' | 'ŗ' | 'ř' | 'ȑ' | 'ȓ' | 'ṙ' | 'ṛ' | 'ṝ' | 'ṟ' => 'r',
        'Ŕ' | 'Ŗ' | 'Ř' | 'Ȑ' | 'Ȓ' | 'Ṙ' | 'Ṛ' | 'Ṝ' | 'Ṟ' => 'R',
        'ł' | 'ĺ' | 'ļ' | 'ľ' | 'ŀ' => 'l',
        'Ł' | 'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' => 'L',
        'đ' | 'ď' | 'ḋ' | 'ḍ' | 'ḏ' | 'ḑ' | 'ḓ' => 'd',
        'Đ' | 'Ď' | 'Ḋ' | 'Ḍ' | 'Ḏ' | 'Ḑ' | 'Ḓ' => 'D',
        'ť' | 'ţ' | 'ț' | 'ṫ' | 'ṭ' | 'ṯ' | 'ṱ' => 't',
        'Ť' | 'Ţ' | 'Ț' | 'Ṫ' | 'Ṭ' | 'Ṯ' | 'Ṱ' => 'T',
        'ğ' | 'ĝ' | 'ġ' | 'ģ' | 'ǧ' | 'ǵ' | 'ḡ' => 'g',
        'Ğ' | 'Ĝ' | 'Ġ' | 'Ģ' | 'Ǧ' | 'Ǵ' | 'Ḡ' => 'G',
        'ĥ' | 'ħ' | 'ḣ' | 'ḥ' | 'ḧ' | 'ḩ' | 'ḫ' => 'h',
        'Ĥ' | 'Ħ' | 'Ḣ' | 'Ḥ' | 'Ḧ' | 'Ḩ' | 'Ḫ' => 'H',
        _ => c,
    }
}

fn build_wordpiece_tries(
    vocab: &HashMap<String, u32>,
    continuing_prefix: &str,
    special_token_ids: &HashSet<u32>,
) -> (PopcountTrie, PopcountTrie) {
    let root_trie = PopcountTrie::build(
        vocab
            .iter()
            .filter(|(tok, id)| !tok.is_empty() && !special_token_ids.contains(id))
            .map(|(tok, &id)| (tok.as_bytes(), id, DEFAULT_TRIE_SCORE)),
    );
    let cont_trie = PopcountTrie::build(vocab.iter().filter_map(|(tok, &id)| {
        if special_token_ids.contains(&id) {
            return None;
        }
        let suffix = tok.strip_prefix(continuing_prefix)?;
        (!suffix.is_empty()).then_some((suffix.as_bytes(), id, DEFAULT_TRIE_SCORE))
    }));
    (root_trie, cont_trie)
}

impl WordPieceTokenizer {
    /// Construct a [`WordPieceTokenizer`] from an explicit vocabulary map and configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `unk_token` is missing from `vocab`.
    pub fn from_vocab_and_config<S: std::hash::BuildHasher>(
        vocab: HashMap<String, u32, S>,
        config: WordPieceConfig,
    ) -> Result<Self> {
        Self::from_vocab_and_config_with_special(vocab, config, &[])
    }

    fn from_vocab_and_config_with_special<S: std::hash::BuildHasher>(
        vocab: HashMap<String, u32, S>,
        config: WordPieceConfig,
        extra_special: &[u32],
    ) -> Result<Self> {
        let vocab: HashMap<String, u32> = vocab.into_iter().collect();
        let unk_token_id = vocab.get(&config.unk_token).copied().ok_or_else(|| {
            Error::Config(format!(
                "WordPiece vocabulary missing unk_token '{}'",
                config.unk_token
            ))
        })?;

        let vocab_size = vocab.len();
        let cls_token_id = vocab.get(DEFAULT_CLS_TOKEN).copied();
        let sep_token_id = vocab.get(DEFAULT_SEP_TOKEN).copied();
        let pad_token_id = vocab.get(DEFAULT_PAD_TOKEN).copied();
        let mask_token_id = vocab.get(DEFAULT_MASK_TOKEN).copied();

        let mut special_token_ids = HashSet::new();
        special_token_ids.insert(unk_token_id);
        for id in [cls_token_id, sep_token_id, pad_token_id, mask_token_id]
            .into_iter()
            .flatten()
        {
            special_token_ids.insert(id);
        }
        for &sid in extra_special {
            special_token_ids.insert(sid);
        }

        let (root_trie, cont_trie) = build_wordpiece_tries(
            &vocab,
            &config.continuing_subword_prefix,
            &special_token_ids,
        );

        let mut max_id = 0u32;
        for &id in vocab.values() {
            if id > max_id {
                max_id = id;
            }
        }
        let total_size = (max_id as usize).saturating_add(1).max(vocab_size);
        let max_vocab = crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE;
        if total_size > max_vocab {
            return Err(Error::Config(format!(
                "WordPiece vocabulary size {total_size} exceeds maximum {max_vocab}"
            )));
        }
        let mut id_to_token = vec![String::new(); total_size];
        for (tok, &id) in &vocab {
            let idx = id as usize;
            if let Some(slot) = id_to_token.get_mut(idx) {
                slot.clone_from(tok);
            }
        }

        let all_eos_token_ids = sep_token_id.map_or_else(Vec::new, |id| vec![id]);

        let mut added_list = Vec::new();
        for &spec_id in &special_token_ids {
            let idx = spec_id as usize;
            if let Some(tok_str) = id_to_token.get(idx)
                && !tok_str.is_empty()
            {
                added_list.push((tok_str.clone(), spec_id));
            }
        }
        let added_tokens = AddedTokenIndex::new(added_list);

        let strip_accents = config.strip_accents.unwrap_or(config.do_lower_case);
        let normalization = WordPieceNormalization {
            do_lower_case: config.do_lower_case,
            strip_accents,
            clean_text: config.clean_text,
        };

        Ok(Self {
            vocab_size,
            root_trie,
            cont_trie,
            id_to_token,
            unk_token: config.unk_token,
            unk_token_id,
            continuing_subword_prefix: config.continuing_subword_prefix,
            max_input_chars_per_word: config.max_input_chars_per_word,
            normalization,
            handle_chinese_chars: config.handle_chinese_chars,
            cls_token_id,
            sep_token_id,
            pad_token_id,
            mask_token_id,
            special_token_ids,
            all_eos_token_ids,
            added_tokens,
        })
    }

    /// Construct a [`WordPieceTokenizer`] from `tokenizer.json` value and parent directory context.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `val` is malformed or missing mandatory fields.
    pub fn from_json_in_dir(val: &Value, _dir: &Path) -> Result<Self> {
        Self::from_json(val)
    }

    /// Construct a [`WordPieceTokenizer`] from raw `tokenizer.json` UTF-8 bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `bytes` cannot be parsed or lacks a valid `WordPiece` vocabulary.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let val: Value = serde_json::from_slice(bytes).map_err(|err| {
            Error::Config(format!("Failed parsing WordPiece tokenizer JSON: {err}"))
        })?;
        Self::from_json(&val)
    }

    /// Construct a [`WordPieceTokenizer`] directly from a parsed `tokenizer.json` [`Value`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `val` does not declare `model.type == "WordPiece"` or has invalid vocab.
    pub fn from_json(val: &Value) -> Result<Self> {
        let model = val
            .get("model")
            .ok_or_else(|| Error::Config("Missing 'model' object in tokenizer JSON".to_owned()))?;
        let m_type = model.get("type").and_then(Value::as_str).unwrap_or("");
        if !m_type.eq_ignore_ascii_case(MODEL_TYPE_WORDPIECE) {
            return Err(Error::Config(format!(
                "Expected model.type '{MODEL_TYPE_WORDPIECE}', got '{m_type}'"
            )));
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                Error::Config("Missing or invalid 'vocab' map in WordPiece model".to_owned())
            })?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            let id = v.as_u64().ok_or_else(|| {
                Error::Config(format!("Non-numeric token ID in WordPiece vocab: {k}"))
            })?;
            let id_u32 = u32::try_from(id).map_err(|e| Error::Config(e.to_string()))?;
            vocab.insert(k.clone(), id_u32);
        }

        let mut config = WordPieceConfig::default();
        if let Some(unk) = model.get("unk_token").and_then(Value::as_str) {
            unk.clone_into(&mut config.unk_token);
        }
        if let Some(prefix) = model
            .get("continuing_subword_prefix")
            .and_then(Value::as_str)
        {
            prefix.clone_into(&mut config.continuing_subword_prefix);
        }
        if let Some(max_chars) = model
            .get("max_input_chars_per_word")
            .and_then(Value::as_u64)
        {
            config.max_input_chars_per_word = usize::try_from(max_chars)
                .map_err(|e| Error::Config(format!("Invalid max_input_chars_per_word: {e}")))?;
        }

        if let Some(norm) = val.get("normalizer") {
            if let Some(clean) = norm.get("clean_text").and_then(Value::as_bool) {
                config.clean_text = clean;
            }
            if let Some(cjk) = norm.get("handle_chinese_chars").and_then(Value::as_bool) {
                config.handle_chinese_chars = cjk;
            }
            if let Some(lower) = norm.get("lowercase").and_then(Value::as_bool) {
                config.do_lower_case = lower;
            }
            if let Some(strip) = norm.get("strip_accents").and_then(Value::as_bool) {
                config.strip_accents = Some(strip);
            }
        }

        let mut extra_special_ids = Vec::new();
        let mut extra_added_tokens = Vec::new();
        if let Some(added_arr) = val.get("added_tokens").and_then(Value::as_array) {
            for item in added_arr {
                if let (Some(id_u64), Some(content)) = (
                    item.get("id").and_then(Value::as_u64),
                    item.get("content").and_then(Value::as_str),
                ) {
                    let id_u32 = u32::try_from(id_u64).map_err(|e| Error::Config(e.to_string()))?;
                    vocab.entry(content.to_owned()).or_insert(id_u32);
                    let is_special = item
                        .get("special")
                        .and_then(Value::as_bool)
                        .is_some_and(|flag| flag);
                    if is_special {
                        extra_special_ids.push(id_u32);
                    }
                    extra_added_tokens.push((content.to_owned(), id_u32));
                }
            }
        }

        let mut tok = Self::from_vocab_and_config_with_special(vocab, config, &extra_special_ids)?;
        if !extra_added_tokens.is_empty() {
            for &spec_id in &tok.special_token_ids {
                if let Some(piece) = tok.id_to_token.get(spec_id as usize)
                    && !piece.is_empty()
                    && !extra_added_tokens.iter().any(|(_, eid)| *eid == spec_id)
                {
                    extra_added_tokens.push((piece.clone(), spec_id));
                }
            }
            tok.added_tokens = AddedTokenIndex::new(extra_added_tokens);
        }
        Ok(tok)
    }

    /// Construct a [`WordPieceTokenizer`] from an array of vocabulary tokens and optional special IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if `tokens` is empty or lacks an unknown token.
    pub fn from_tokens(tokens: &[String], unk_token: Option<&str>) -> Result<Self> {
        let unk_str = unk_token.unwrap_or(DEFAULT_UNK_TOKEN);
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|e| Error::Config(e.to_string()))?;
            vocab.insert(tok.clone(), id);
        }
        if !vocab.contains_key(unk_str) {
            return Err(Error::Config(format!(
                "Vocabulary tokens missing unk_token '{unk_str}'"
            )));
        }
        let config = WordPieceConfig {
            unk_token: unk_str.to_owned(),
            ..WordPieceConfig::default()
        };
        Self::from_vocab_and_config(vocab, config)
    }

    /// Construct a [`WordPieceTokenizer`] from parsed GGUF header metadata
    /// (`tokenizer.ggml.model == "bert"` or `"wordpiece"`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `tokenizer.ggml.model` is not BERT/`WordPiece` or required metadata is missing.
    pub fn from_gguf_metadata(meta: &crate::gguf_vocab::GgufTokenizerMetadata) -> Result<Self> {
        let model = meta.model.as_deref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.model' in GGUF metadata".to_owned())
        })?;
        if !crate::gguf_vocab::GgufTokenizerMetadata::is_wordpiece_model(model) {
            return Err(Error::Config(format!(
                "GGUF tokenizer model '{model}' != '{GGUF_TOKENIZER_MODEL_BERT}'"
            )));
        }

        let token_list = meta.tokens.as_ref().ok_or_else(|| {
            Error::Config("Missing 'tokenizer.ggml.tokens' array in GGUF metadata".to_owned())
        })?;

        let unk_str = match meta.unk_token_id.map(usize::try_from) {
            Some(Ok(idx)) => token_list
                .get(idx)
                .cloned()
                .unwrap_or_else(|| DEFAULT_UNK_TOKEN.to_owned()),
            Some(Err(err)) => {
                return Err(Error::Config(format!(
                    "GGUF unk_token_id exceeds usize: {err}"
                )));
            }
            None => DEFAULT_UNK_TOKEN.to_owned(),
        };

        let mut vocab = HashMap::with_capacity(token_list.len());
        let mut extra_special = Vec::new();
        for (idx, piece) in token_list.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|e| Error::Config(e.to_string()))?;
            if meta
                .token_types
                .as_ref()
                .and_then(|types| types.get(idx))
                .copied()
                == Some(GGUF_TOKEN_TYPE_CONTROL)
            {
                extra_special.push(id);
            }
            vocab.insert(piece.clone(), id);
        }
        let is_valid_id = |id: u32| matches!(usize::try_from(id), Ok(u) if u < token_list.len());
        for sid in [
            meta.bos_token_id,
            meta.eos_token_id,
            meta.cls_token_id,
            meta.sep_token_id,
            meta.pad_token_id,
        ]
        .into_iter()
        .flatten()
        {
            if is_valid_id(sid) {
                extra_special.push(sid);
            }
        }
        let config = WordPieceConfig {
            unk_token: unk_str,
            ..WordPieceConfig::default()
        };
        let mut tok = Self::from_vocab_and_config_with_special(vocab, config, &extra_special)?;
        if let Some(cid) = meta
            .cls_token_id
            .or(meta.bos_token_id)
            .filter(|&id| is_valid_id(id))
        {
            tok.cls_token_id = Some(cid);
        }
        if let Some(sid) = meta
            .sep_token_id
            .or(meta.eos_token_id)
            .filter(|&id| is_valid_id(id))
        {
            tok.sep_token_id = Some(sid);
            tok.all_eos_token_ids = vec![sid];
        }
        if let Some(pid) = meta.pad_token_id.filter(|&id| is_valid_id(id)) {
            tok.pad_token_id = Some(pid);
        }
        Ok(tok)
    }

    /// Construct a [`WordPieceTokenizer`] from GGUF binary bytes (`tokenizer.ggml.model == "bert"`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if GGUF magic is invalid or model is not BERT.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_bytes(bytes)?;
        Self::from_gguf_metadata(&meta)
    }

    /// Stream-load a [`WordPieceTokenizer`] from a `.gguf` file on disk without reading
    /// tensor weight payloads into RAM.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if file reading fails or GGUF is invalid.
    pub fn from_gguf_file(path: impl AsRef<Path>) -> Result<Self> {
        let meta = crate::gguf_vocab::read_gguf_tokenizer_metadata_from_file(path.as_ref())?;
        Self::from_gguf_metadata(&meta)
    }

    /// Override the accent stripping behavior (used for Gate R parity testing).
    #[must_use]
    pub const fn with_strip_accents(mut self, strip: bool) -> Self {
        self.normalization.strip_accents = strip;
        self
    }

    /// Return the string representation of the unknown token.
    #[must_use]
    pub fn unk_token(&self) -> &str {
        &self.unk_token
    }

    /// Return the unknown token ID.
    #[must_use]
    pub const fn unk_token_id(&self) -> u32 {
        self.unk_token_id
    }

    /// Return the padding token ID if defined.
    #[must_use]
    pub const fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    /// Return the mask token ID if defined.
    #[must_use]
    pub const fn mask_token_id(&self) -> Option<u32> {
        self.mask_token_id
    }

    /// Clean, CJK-expand, lowercase, and accent-strip `text` into caller-owned `out`.
    pub fn normalize_into(&self, text: &str, out: &mut String) {
        out.clear();
        if out.capacity() < text.len() {
            out.reserve(text.len());
        }
        for c in text.chars() {
            if self.normalization.clean_text {
                if c == '\0' || c == '\u{FFFD}' || is_control_char(c) {
                    continue;
                }
                if c == '\t' || c == '\n' || c == '\r' {
                    out.push(ASCII_SPACE);
                    continue;
                }
            }

            if self.handle_chinese_chars && is_cjk_char(c as u32) {
                out.push(ASCII_SPACE);
                out.push(c);
                out.push(ASCII_SPACE);
                continue;
            }

            let normalized_char = if self.normalization.strip_accents {
                if is_combining_mark(c) {
                    continue;
                }
                strip_accent_char(c)
            } else {
                c
            };

            if self.normalization.do_lower_case {
                for lc in normalized_char.to_lowercase() {
                    out.push(lc);
                }
            } else {
                out.push(normalized_char);
            }
        }
    }

    /// Clean, CJK-expand, lowercase, and accent-strip the raw text slice.
    #[must_use]
    pub fn normalize(&self, text: &str) -> String {
        let mut out =
            String::with_capacity(text.len().saturating_mul(NORMALIZE_CAPACITY_MULTIPLIER));
        self.normalize_into(text, &mut out);
        out
    }

    fn for_each_basic_token(text: &str, mut on_word: impl FnMut(&str)) {
        for chunk in text.split_whitespace() {
            let mut run_start = 0usize;
            for (idx, c) in chunk.char_indices() {
                if is_bert_punctuation(c) {
                    if idx > run_start
                        && let Some(word) = chunk.get(run_start..idx)
                    {
                        on_word(word);
                    }
                    let punct_end = idx + c.len_utf8();
                    if let Some(punct) = chunk.get(idx..punct_end) {
                        on_word(punct);
                    }
                    run_start = punct_end;
                }
            }
            if run_start < chunk.len()
                && let Some(word) = chunk.get(run_start..)
            {
                on_word(word);
            }
        }
    }

    /// Split normalized text into BERT words by whitespace and punctuation.
    #[must_use]
    pub fn tokenize_basic(&self, text: &str) -> Vec<String> {
        let mut words = Vec::new();
        Self::for_each_basic_token(text, |word| words.push(word.to_owned()));
        words
    }

    /// Tokenize a single basic word using $O(L)$ greedy longest-match [`PopcountTrie`] lookup.
    pub fn tokenize_word(&self, word: &str, out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        if word.len() > self.max_input_chars_per_word
            && word.chars().count() > self.max_input_chars_per_word
        {
            out.push(self.unk_token_id);
            return;
        }

        let word_out_start = out.len();
        let bytes = word.as_bytes();
        let mut start = 0usize;

        while let Some(rem) = bytes.get(start..) {
            if rem.is_empty() {
                break;
            }
            let trie = if start == 0 {
                &self.root_trie
            } else {
                &self.cont_trie
            };
            if let Some((matched_len, id)) = trie.find_longest_prefix(rem) {
                out.push(id);
                start += matched_len;
            } else {
                out.truncate(word_out_start);
                out.push(self.unk_token_id);
                return;
            }
        }
    }

    fn encode_plain_slice_into(
        &self,
        slice: &str,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) {
        self.normalize_into(slice, &mut scratch.norm_text);
        Self::for_each_basic_token(&scratch.norm_text, |word| {
            self.tokenize_word(word, out);
        });
    }
}

impl Tokenizer for WordPieceTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let start_pos = out.len();
        let pre_cls = if options.add_special {
            self.cls_token_id
        } else {
            None
        };
        if let Some(cls) = pre_cls {
            out.push(cls);
        }

        if options.parse_special {
            let mut cursor = 0usize;
            while cursor < text.len() {
                if let Some(found) = self.added_tokens.find_from(text, cursor) {
                    if found.start > cursor
                        && let Some(slice) = text.get(cursor..found.start)
                    {
                        self.encode_plain_slice_into(slice, scratch, out);
                    }
                    let is_duplicate_leading_cls =
                        pre_cls == Some(found.id) && out.len() == start_pos + 1;
                    if !is_duplicate_leading_cls {
                        out.push(found.id);
                    }
                    cursor = found.end.max(cursor.saturating_add(1));
                } else {
                    if let Some(slice) = text.get(cursor..) {
                        self.encode_plain_slice_into(slice, scratch, out);
                    }
                    break;
                }
            }
        } else {
            self.encode_plain_slice_into(text, scratch, out);
        }

        if options.add_special
            && let Some(sep) = self.sep_token_id
            && out.get(start_pos..).and_then(<[u32]>::last).copied() != Some(sep)
        {
            out.push(sep);
        }

        Ok(())
    }

    fn decode_into(&self, ids: &[u32], options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        let mut text_buf = String::new();

        for &id in ids {
            if options.skip_special && self.special_token_ids.contains(&id) {
                continue;
            }
            let idx = id as usize;
            let Some(piece) = self.id_to_token.get(idx) else {
                continue;
            };

            if let Some(subword) = piece.strip_prefix(&self.continuing_subword_prefix) {
                text_buf.push_str(subword);
            } else if matches!(piece.as_str(), "!" | "," | "." | "?") {
                text_buf.push_str(piece);
            } else {
                if !text_buf.is_empty() && !text_buf.ends_with(' ') {
                    text_buf.push(' ');
                }
                text_buf.push_str(piece);
            }
        }

        out.extend_from_slice(text_buf.as_bytes());
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.sep_token_id
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.all_eos_token_ids
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.cls_token_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l174_b1_wordpiece_encode_into_scratch_reuse_compound_and_99_char_oov() {
        let mut vocab = HashMap::new();
        for (idx, tok) in [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "un", "##aff", "##able", "pre", "##fill",
            "##ing", "a", "##a", ",", "!",
        ]
        .into_iter()
        .enumerate()
        {
            let id = u32::try_from(idx).expect("vocab index fits u32");
            assert!(vocab.insert(tok.to_owned(), id).is_none());
        }

        let tokenizer =
            WordPieceTokenizer::from_vocab_and_config(vocab, WordPieceConfig::default())
                .expect("build WordPieceTokenizer");

        let oov_99_with_prefix = format!("{}z", "a".repeat(98));
        assert_eq!(oov_99_with_prefix.chars().count(), 99);
        let valid_99_subwords = "a".repeat(99);
        let over_limit_101 = "a".repeat(101);

        let mut scratch = EncodeScratch::new();
        let mut out = Vec::new();
        let sentence = format!("Unaffable, prefilling! {oov_99_with_prefix} {over_limit_101}");
        tokenizer
            .encode_into(&sentence, EncodeOptions::DEFAULT, &mut scratch, &mut out)
            .expect("warm-up encode_into");

        // [CLS]=2, un=5, ##aff=6, ##able=7, ,=13, pre=8, ##fill=9, ##ing=10, !=14, [UNK]=1, [UNK]=1, [SEP]=3
        assert_eq!(out, vec![2, 5, 6, 7, 13, 8, 9, 10, 14, 1, 1, 3]);
        assert!(
            scratch.norm_text.capacity() >= sentence.len(),
            "encode_into must populate reusable EncodeScratch::norm_text buffer"
        );

        let norm_ptr = scratch.norm_text.as_ptr();
        let norm_cap = scratch.norm_text.capacity();
        out.clear();

        tokenizer
            .encode_into(&sentence, EncodeOptions::DEFAULT, &mut scratch, &mut out)
            .expect("steady-state encode_into");
        assert_eq!(out, vec![2, 5, 6, 7, 13, 8, 9, 10, 14, 1, 1, 3]);
        assert_eq!(scratch.norm_text.as_ptr(), norm_ptr);
        assert_eq!(scratch.norm_text.capacity(), norm_cap);

        // Verify 99-char in-vocab subword chain decomposes into 1 root + 98 continuations.
        out.clear();
        tokenizer
            .encode_into(
                &valid_99_subwords,
                EncodeOptions::NO_SPECIAL,
                &mut scratch,
                &mut out,
            )
            .expect("encode 99-char valid subword chain");
        assert_eq!(out.len(), 99);
        assert_eq!(out[0], 11);
        assert!(out[1..].iter().all(|&id| id == 12));
    }
}
