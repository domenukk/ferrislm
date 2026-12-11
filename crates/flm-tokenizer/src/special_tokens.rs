//! Unified special-token resolution for BPE and Unigram tokenizers.
//!
//! Resolution priority order:
//! 1. `tokenizer_config.json`
//! 2. `generation_config.json`
//! 3. `config.json`
//! 4. `special_tokens_map.json`
//! 5. Vocabulary heuristics
//!
//! If no End-Of-Sequence token is found after consulting all five sources,
//! loading fails with [`Error::Config`] naming every source consulted.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use flm_common::{Error, Result};
use serde_json::Value;

use crate::json_io;

/// Standard filenames for `HuggingFace` tokenizer assets.
pub mod filenames {
    /// File containing tokenizer model vocab, merges, and added tokens.
    pub const TOKENIZER_JSON: &str = "tokenizer.json";
    /// File containing special tokens mappings.
    pub const SPECIAL_TOKENS_MAP_JSON: &str = "special_tokens_map.json";
    /// File containing tokenizer configuration options.
    pub const TOKENIZER_CONFIG_JSON: &str = "tokenizer_config.json";
    /// File containing generation configuration options.
    pub const GENERATION_CONFIG_JSON: &str = "generation_config.json";
    /// File containing model architecture configuration.
    pub const CONFIG_JSON: &str = "config.json";
}

/// JSON key constants for special tokens configuration.
pub mod json_keys {
    /// End-of-sequence token key.
    pub const EOS_TOKEN: &str = "eos_token";
    /// End-of-sequence token ID key.
    pub const EOS_TOKEN_ID: &str = "eos_token_id";
    /// End-of-turn token key (`<turn|>` in Gemma 4).
    pub const EOT_TOKEN: &str = "eot_token";
    /// End-of-turn token ID key.
    pub const EOT_TOKEN_ID: &str = "eot_token_id";
    /// Beginning-of-sequence token key.
    pub const BOS_TOKEN: &str = "bos_token";
    /// Beginning-of-sequence token ID key.
    pub const BOS_TOKEN_ID: &str = "bos_token_id";
    /// Padding token key.
    pub const PAD_TOKEN: &str = "pad_token";
    /// Padding token ID key.
    pub const PAD_TOKEN_ID: &str = "pad_token_id";
    /// Unknown token key.
    pub const UNK_TOKEN: &str = "unk_token";
    /// Unknown token ID key.
    pub const UNK_TOKEN_ID: &str = "unk_token_id";
    /// Content string key inside token object.
    pub const CONTENT: &str = "content";
    /// Prepend BOS flag key.
    pub const ADD_BOS_TOKEN: &str = "add_bos_token";
    /// Append EOS flag key.
    pub const ADD_EOS_TOKEN: &str = "add_eos_token";
    /// Added tokens decoder map key.
    pub const ADDED_TOKENS_DECODER: &str = "added_tokens_decoder";
    /// Special token flag key.
    pub const SPECIAL: &str = "special";
    /// Chat template key.
    pub const CHAT_TEMPLATE: &str = "chat_template";
    /// Template field inside template item.
    pub const TEMPLATE: &str = "template";
}

/// The five sources consulted during special-token resolution, in exact priority order.
pub const RESOLUTION_SOURCES: [&str; 5] = [
    filenames::TOKENIZER_CONFIG_JSON,
    filenames::GENERATION_CONFIG_JSON,
    filenames::CONFIG_JSON,
    filenames::SPECIAL_TOKENS_MAP_JSON,
    "vocabulary heuristics",
];

/// Prefix for the error returned when no EOS token is found after consulting all sources.
pub const ERR_NO_EOS_PREFIX: &str = "No eos_token found after consulting ";

/// Vocabulary heuristic candidates for End-Of-Sequence tokens, checked in priority order.
pub const HEURISTIC_EOS_CANDIDATES: [&str; 12] = [
    "<|role_end|>",
    crate::chat_template_dialects::inkling2::INKLING2_MODEL_END_SAMPLING,
    crate::chat_template_dialects::harmony::HARMONY_RETURN,
    "<|endoftext|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<turn|>",
    crate::chat_template_dialects::extended::GIGACHAT4_MESSAGE_SEP,
    "<|end_of_text|>",
    "</s>",
    "<eos>",
    "<|eos|>",
];

/// Vocabulary heuristic candidates for Beginning-Of-Sequence tokens, checked in priority order.
pub const HEURISTIC_BOS_CANDIDATES: [&str; 4] =
    ["<|startoftext|>", "<s>", "<bos>", "<|begin_of_text|>"];

/// Vocabulary heuristic candidates for Padding tokens, checked in priority order.
pub const HEURISTIC_PAD_CANDIDATES: [&str; 3] = ["<|endoftext|>", "<pad>", "<|pad|>"];

/// Vocabulary heuristic candidate for Unknown token.
pub const HEURISTIC_UNK_CANDIDATE: &str = "<unk>";

/// A lookup interface for token-to-ID mappings.
pub trait VocabLookup {
    /// Look up the numeric ID for a given token string.
    #[must_use]
    fn get_token_id(&self, token: &str) -> Option<u32>;
}

impl<S: std::hash::BuildHasher> VocabLookup for HashMap<String, u32, S> {
    fn get_token_id(&self, token: &str) -> Option<u32> {
        self.get(token).copied()
    }
}

impl<T: VocabLookup + ?Sized> VocabLookup for &T {
    fn get_token_id(&self, token: &str) -> Option<u32> {
        (**self).get_token_id(token)
    }
}

/// Result of resolving special tokens from companion configs and vocabulary heuristics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSpecialTokens {
    /// Primary EOS token ID.
    pub primary_eos: u32,
    /// All recognized EOS token IDs in deterministic order, deduplicated.
    pub eos_tokens: Vec<u32>,
    /// BOS token ID if declared or found in vocabulary.
    pub bos_token: Option<u32>,
    /// PAD token ID if declared or found in vocabulary.
    pub pad_token: Option<u32>,
    /// UNK token ID if declared or found in vocabulary.
    pub unk_token: Option<u32>,
    /// All special token IDs (including EOS, BOS, PAD, UNK, and added tokens).
    pub special_token_ids: HashSet<u32>,
    /// Prepend BOS flag if specified by config.
    pub add_bos_token: Option<bool>,
    /// Append EOS flag if specified by config.
    pub add_eos_token: Option<bool>,
    /// Chat template Jinja string if specified by config.
    pub chat_template: Option<String>,
}

/// Extract a list of string tokens from a JSON value (string, object with `content`, or array of either).
#[must_use]
pub fn extract_token_strings(val: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(v) = val else {
        return out;
    };
    if let Some(s) = v.as_str() {
        out.push(s.to_owned());
    } else if let Some(arr) = v.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.to_owned());
            } else if let Some(content) = item.get(json_keys::CONTENT).and_then(Value::as_str) {
                out.push(content.to_owned());
            }
        }
    } else if let Some(content) = v.get(json_keys::CONTENT).and_then(Value::as_str) {
        out.push(content.to_owned());
    }
    out
}

/// Extract a single string token from a JSON value.
#[must_use]
pub fn extract_single_token_string(val: Option<&Value>) -> Option<String> {
    extract_token_strings(val).into_iter().next()
}

/// Extract a single token ID from a JSON field.
#[must_use]
pub fn extract_token_id(val: Option<&Value>) -> Option<u32> {
    let v = val?;
    if let Some(id_u64) = v.as_u64() {
        return match u32::try_from(id_u64) {
            Ok(id) => Some(id),
            Err(err) => {
                tracing::debug!(id_u64, error = %err, "special token ID exceeds u32::MAX");
                None
            }
        };
    }
    if let Some(arr) = v.as_array() {
        return arr
            .first()
            .and_then(Value::as_u64)
            .and_then(|x| match u32::try_from(x) {
                Ok(id) => Some(id),
                Err(err) => {
                    tracing::debug!(x, error = %err, "special token array element ID exceeds u32::MAX");
                    None
                }
            });
    }
    None
}

/// Parse `eos_token_id` values from a JSON configuration object.
///
/// # Errors
/// Returns [`Error::Config`] if `eos_token_id` has an invalid schema or overflows `u32`.
pub fn parse_eos_token_ids(json: &Value) -> Result<Vec<u32>> {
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
            let id = u32::try_from(id_u64).map_err(|err| {
                Error::Config(format!("eos_token_id element {id_u64} exceeds u32: {err}"))
            })?;
            ids.push(id);
        }
        return Ok(ids);
    }
    Err(Error::Config(format!(
        "Invalid eos_token_id value in JSON (expected integer or array of integers): {eos_val}"
    )))
}

/// Extract chat template string from a JSON configuration object.
#[must_use]
pub fn extract_chat_template(json: &Value) -> Option<String> {
    if let Some(s) = json.get(json_keys::CHAT_TEMPLATE).and_then(Value::as_str) {
        return Some(s.to_owned());
    }
    if let Some(arr) = json.get(json_keys::CHAT_TEMPLATE).and_then(Value::as_array) {
        for item in arr {
            if let Some(template) = item.get(json_keys::TEMPLATE).and_then(Value::as_str) {
                return Some(template.to_owned());
            }
        }
    }
    None
}

/// Extract added tokens from `added_tokens_decoder` in `tokenizer_config.json`.
#[must_use]
pub fn extract_added_tokens_decoder(json: &Value) -> HashMap<String, (u32, bool)> {
    let mut added = HashMap::new();
    let Some(obj) = json
        .get(json_keys::ADDED_TOKENS_DECODER)
        .and_then(Value::as_object)
    else {
        return added;
    };
    for (id_str, info_val) in obj {
        let Ok(id_u64) = id_str.parse::<u64>() else {
            continue;
        };
        let Ok(id) = u32::try_from(id_u64) else {
            continue;
        };
        let Some(content) = info_val.get(json_keys::CONTENT).and_then(Value::as_str) else {
            continue;
        };
        let special = info_val
            .get(json_keys::SPECIAL)
            .and_then(Value::as_bool)
            .is_some_and(|b| b);
        added.insert(content.to_owned(), (id, special));
    }
    added
}

/// Set of special token numeric IDs.
pub type SpecialTokenIdSet = HashSet<u32>;

/// Unified special token resolver following the canonical resolution order.
#[derive(Debug, Clone, Copy)]
pub struct SpecialTokenResolver;

impl SpecialTokenResolver {
    /// Resolve special tokens from companion files in `dir`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if no EOS token is resolvable after consulting all sources,
    /// or if any companion JSON file is malformed.
    pub fn resolve_from_dir(
        vocab: &impl VocabLookup,
        dir: &Path,
        initial_special_tokens: &HashSet<u32>,
    ) -> Result<ResolvedSpecialTokens> {
        let tok_cfg = json_io::read_json_if_present(&dir.join(filenames::TOKENIZER_CONFIG_JSON))?;
        let gen_cfg = json_io::read_json_if_present(&dir.join(filenames::GENERATION_CONFIG_JSON))?;
        let cfg = json_io::read_json_if_present(&dir.join(filenames::CONFIG_JSON))?;
        let spec_map =
            json_io::read_json_if_present(&dir.join(filenames::SPECIAL_TOKENS_MAP_JSON))?;

        Self::resolve(
            vocab,
            tok_cfg.as_ref(),
            gen_cfg.as_ref(),
            cfg.as_ref(),
            spec_map.as_ref(),
            initial_special_tokens,
        )
    }

    /// Resolve special tokens without companion directory (sources 1-4 absent, heuristics only).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if no EOS token is resolvable from vocabulary heuristics.
    pub fn resolve_without_dir(
        vocab: &impl VocabLookup,
        initial_special_tokens: &HashSet<u32>,
    ) -> Result<ResolvedSpecialTokens> {
        Self::resolve(vocab, None, None, None, None, initial_special_tokens)
    }

    /// Resolve special tokens across the five canonical sources in strict priority order:
    /// `tokenizer_config.json` -> `generation_config.json` -> `config.json` -> `special_tokens_map.json` -> vocabulary heuristics.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if no EOS token is resolvable after consulting all sources,
    /// naming every source consulted in the error message.
    pub fn resolve(
        vocab: &impl VocabLookup,
        tokenizer_config: Option<&Value>,
        generation_config: Option<&Value>,
        config: Option<&Value>,
        special_tokens_map: Option<&Value>,
        initial_special_tokens: &HashSet<u32>,
    ) -> Result<ResolvedSpecialTokens> {
        let mut state = ResolutionAccumulator::new(initial_special_tokens.clone());

        if let Some(json) = tokenizer_config {
            state.apply_tokenizer_config(vocab, json)?;
        }

        for json in [generation_config, config].into_iter().flatten() {
            state.apply_gen_or_model_config(vocab, json)?;
        }

        if let Some(json) = special_tokens_map {
            state.apply_special_tokens_map(vocab, json);
        }

        state.apply_heuristics(vocab);
        state.into_resolved()
    }
}

struct ResolutionAccumulator {
    primary_eos: Option<u32>,
    eos_tokens: Vec<u32>,
    bos_token: Option<u32>,
    pad_token: Option<u32>,
    unk_token: Option<u32>,
    special_token_ids: HashSet<u32>,
    bos_flag: Option<bool>,
    eos_flag: Option<bool>,
    chat_template: Option<String>,
}

impl ResolutionAccumulator {
    const fn new(special_token_ids: HashSet<u32>) -> Self {
        Self {
            primary_eos: None,
            eos_tokens: Vec::new(),
            bos_token: None,
            pad_token: None,
            unk_token: None,
            special_token_ids,
            bos_flag: None,
            eos_flag: None,
            chat_template: None,
        }
    }

    fn record_eos(&mut self, val: u32) {
        if self.primary_eos.is_none() {
            self.primary_eos = Some(val);
        }
        if !self.eos_tokens.contains(&val) {
            self.eos_tokens.push(val);
        }
        self.special_token_ids.insert(val);
    }

    fn apply_tokenizer_config(&mut self, vocab: &impl VocabLookup, json: &Value) -> Result<()> {
        let added_tokens = extract_added_tokens_decoder(json);
        for &(id, is_special) in added_tokens.values() {
            if is_special {
                self.special_token_ids.insert(id);
            }
        }

        let lookup_token = |s: &str| -> Option<u32> {
            vocab
                .get_token_id(s)
                .or_else(|| added_tokens.get(s).map(|(id, _)| *id))
        };

        for s in extract_token_strings(json.get(json_keys::EOS_TOKEN)) {
            if let Some(id) = lookup_token(&s) {
                self.record_eos(id);
            }
        }
        for id in parse_eos_token_ids(json)? {
            self.record_eos(id);
        }
        for s in extract_token_strings(json.get(json_keys::EOT_TOKEN)) {
            if let Some(id) = lookup_token(&s) {
                self.record_eos(id);
            }
        }
        if let Some(id) = extract_token_id(json.get(json_keys::EOT_TOKEN_ID)) {
            self.record_eos(id);
        }

        for (slot, str_key, id_key) in [
            (
                &mut self.bos_token,
                json_keys::BOS_TOKEN,
                json_keys::BOS_TOKEN_ID,
            ),
            (
                &mut self.pad_token,
                json_keys::PAD_TOKEN,
                json_keys::PAD_TOKEN_ID,
            ),
            (
                &mut self.unk_token,
                json_keys::UNK_TOKEN,
                json_keys::UNK_TOKEN_ID,
            ),
        ] {
            if slot.is_none() {
                let found = extract_single_token_string(json.get(str_key))
                    .and_then(|s| lookup_token(&s))
                    .or_else(|| extract_token_id(json.get(id_key)));
                if let Some(id) = found {
                    *slot = Some(id);
                    self.special_token_ids.insert(id);
                }
            }
        }

        if let Some(b) = json.get(json_keys::ADD_BOS_TOKEN).and_then(Value::as_bool) {
            self.bos_flag = Some(b);
        } else if json
            .get("tokenizer_class")
            .and_then(Value::as_str)
            .is_some_and(|cls| cls.starts_with("GemmaTokenizer"))
        {
            self.bos_flag = Some(true);
        }
        if let Some(e) = json.get(json_keys::ADD_EOS_TOKEN).and_then(Value::as_bool) {
            self.eos_flag = Some(e);
        }
        if let Some(tmpl) = extract_chat_template(json) {
            self.chat_template = Some(tmpl);
        }
        Ok(())
    }

    fn apply_gen_or_model_config(&mut self, vocab: &impl VocabLookup, json: &Value) -> Result<()> {
        for id in parse_eos_token_ids(json)? {
            self.record_eos(id);
        }
        for s in extract_token_strings(json.get(json_keys::EOS_TOKEN)) {
            if let Some(id) = vocab.get_token_id(&s) {
                self.record_eos(id);
            }
        }
        if self.bos_token.is_none() {
            if let Some(id) = extract_token_id(json.get(json_keys::BOS_TOKEN_ID)) {
                self.bos_token = Some(id);
                self.special_token_ids.insert(id);
            } else if let Some(s) = extract_single_token_string(json.get(json_keys::BOS_TOKEN))
                && let Some(id) = vocab.get_token_id(&s)
            {
                self.bos_token = Some(id);
                self.special_token_ids.insert(id);
            }
        }
        if self.pad_token.is_none() {
            if let Some(id) = extract_token_id(json.get(json_keys::PAD_TOKEN_ID)) {
                self.pad_token = Some(id);
                self.special_token_ids.insert(id);
            } else if let Some(s) = extract_single_token_string(json.get(json_keys::PAD_TOKEN))
                && let Some(id) = vocab.get_token_id(&s)
            {
                self.pad_token = Some(id);
                self.special_token_ids.insert(id);
            }
        }
        Ok(())
    }

    fn apply_special_tokens_map(&mut self, vocab: &impl VocabLookup, json: &Value) {
        for s in extract_token_strings(json.get(json_keys::EOS_TOKEN)) {
            if let Some(id) = vocab.get_token_id(&s) {
                self.record_eos(id);
            }
        }
        if self.bos_token.is_none()
            && let Some(s) = extract_single_token_string(json.get(json_keys::BOS_TOKEN))
            && let Some(id) = vocab.get_token_id(&s)
        {
            self.bos_token = Some(id);
            self.special_token_ids.insert(id);
        }
        if self.pad_token.is_none()
            && let Some(s) = extract_single_token_string(json.get(json_keys::PAD_TOKEN))
            && let Some(id) = vocab.get_token_id(&s)
        {
            self.pad_token = Some(id);
            self.special_token_ids.insert(id);
        }
        if self.unk_token.is_none()
            && let Some(s) = extract_single_token_string(json.get(json_keys::UNK_TOKEN))
            && let Some(id) = vocab.get_token_id(&s)
        {
            self.unk_token = Some(id);
            self.special_token_ids.insert(id);
        }
    }

    fn apply_heuristics(&mut self, vocab: &impl VocabLookup) {
        for cand in &HEURISTIC_EOS_CANDIDATES {
            if let Some(id) = vocab.get_token_id(cand) {
                self.record_eos(id);
            }
        }
        if self.bos_token.is_none()
            && let Some(id) = HEURISTIC_BOS_CANDIDATES
                .iter()
                .find_map(|c| vocab.get_token_id(c))
        {
            self.bos_token = Some(id);
            self.special_token_ids.insert(id);
        }
        if self.pad_token.is_none()
            && let Some(id) = HEURISTIC_PAD_CANDIDATES
                .iter()
                .find_map(|c| vocab.get_token_id(c))
        {
            self.pad_token = Some(id);
            self.special_token_ids.insert(id);
        }
        if self.unk_token.is_none()
            && let Some(id) = vocab.get_token_id(HEURISTIC_UNK_CANDIDATE)
        {
            self.unk_token = Some(id);
            self.special_token_ids.insert(id);
        }
    }

    fn into_resolved(self) -> Result<ResolvedSpecialTokens> {
        let Some(primary_eos) = self.primary_eos else {
            return Err(Error::Config(format!(
                "{ERR_NO_EOS_PREFIX}{}",
                RESOLUTION_SOURCES.join(", ")
            )));
        };

        Ok(ResolvedSpecialTokens {
            primary_eos,
            eos_tokens: self.eos_tokens,
            bos_token: self.bos_token,
            pad_token: self.pad_token,
            unk_token: self.unk_token,
            special_token_ids: self.special_token_ids,
            add_bos_token: self.bos_flag,
            add_eos_token: self.eos_flag,
            chat_template: self.chat_template,
        })
    }
}
