//! Tokenizer configuration loader parsing `tokenizer_config.json` and special tokens.

use std::{collections::HashMap, path::Path};

use flm_common::Result;
use serde_json::Value;

/// Tokenizer configuration parameters loaded from `tokenizer_config.json`.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    /// Optional chat template string (Jinja format).
    pub chat_template: Option<String>,
    /// List of EOS token strings.
    pub eos_tokens: Vec<String>,
    /// Optional BOS token string.
    pub bos_token: Option<String>,
    /// Optional PAD token string.
    pub pad_token: Option<String>,
    /// Optional UNK token string.
    pub unk_token: Option<String>,
    /// Whether to automatically prepend BOS token during encoding.
    pub add_bos_token: Option<bool>,
    /// Whether to automatically append EOS token during encoding.
    pub add_eos_token: Option<bool>,
    /// Model maximum sequence length if specified.
    pub model_max_length: Option<usize>,
    /// Additional added tokens with special flags.
    pub added_tokens: HashMap<String, AddedTokenInfo>,
}

/// Metadata describing an added or special token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedTokenInfo {
    /// Numeric token ID.
    pub id: u32,
    /// String content representation.
    pub content: String,
    /// Packed matching configuration flags.
    pub flags: crate::AddedTokenFlags,
}

fn extract_token_strings(val: Option<&Value>) -> Vec<String> {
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
            } else if let Some(content) = item.get("content").and_then(Value::as_str) {
                out.push(content.to_owned());
            }
        }
    } else if let Some(content) = v.get("content").and_then(Value::as_str) {
        out.push(content.to_owned());
    }
    out
}

fn extract_single_token_string(val: Option<&Value>) -> Option<String> {
    let list = extract_token_strings(val);
    list.into_iter().next()
}

fn extract_chat_template(json: &Value) -> Option<String> {
    if let Some(s) = json.get("chat_template").and_then(Value::as_str) {
        return Some(s.to_owned());
    }
    if let Some(arr) = json.get("chat_template").and_then(Value::as_array) {
        for item in arr {
            if let Some(template) = item.get("template").and_then(Value::as_str) {
                return Some(template.to_owned());
            }
        }
    }
    None
}

fn extract_added_tokens(json: &Value) -> HashMap<String, AddedTokenInfo> {
    let mut added = HashMap::new();
    let Some(obj) = json.get("added_tokens_decoder").and_then(Value::as_object) else {
        return added;
    };

    for (id_str, info_val) in obj {
        let Ok(id_u64) = id_str.parse::<u64>() else {
            continue;
        };
        let Ok(id) = u32::try_from(id_u64) else {
            continue;
        };
        let Some(content) = info_val.get("content").and_then(Value::as_str) else {
            continue;
        };
        let special: bool = info_val.get("special").and_then(Value::as_bool) == Some(true);
        let normalized: bool = info_val.get("normalized").and_then(Value::as_bool) == Some(true);
        let lstrip: bool = info_val.get("lstrip").and_then(Value::as_bool) == Some(true);
        let rstrip: bool = info_val.get("rstrip").and_then(Value::as_bool) == Some(true);
        let single_word: bool = info_val.get("single_word").and_then(Value::as_bool) == Some(true);
        let flags = crate::AddedTokenFlags::EMPTY
            .with_special(special)
            .with_normalized(normalized)
            .with_lstrip(lstrip)
            .with_rstrip(rstrip)
            .with_single_word(single_word);

        added.insert(
            content.to_owned(),
            AddedTokenInfo {
                id,
                content: content.to_owned(),
                flags,
            },
        );
    }
    added
}

impl TokenizerConfig {
    /// Parse configuration from a `serde_json::Value`.
    #[must_use]
    pub fn from_json(json: &Value) -> Self {
        let chat_template = extract_chat_template(json);
        let eos_tokens = extract_token_strings(json.get("eos_token"));
        let bos_token = extract_single_token_string(json.get("bos_token"));
        let pad_token = extract_single_token_string(json.get("pad_token"));
        let unk_token = extract_single_token_string(json.get("unk_token"));
        let prepend_bos = json.get("add_bos_token").and_then(Value::as_bool);
        let append_eos = json.get("add_eos_token").and_then(Value::as_bool);
        let model_max_length = match json.get("model_max_length").and_then(Value::as_u64) {
            Some(v) => match usize::try_from(v) {
                Ok(u) => Some(u),
                Err(err) => {
                    tracing::trace!(error = %err, "invalid model_max_length conversion");
                    None
                }
            },
            None => None,
        };
        let added_tokens = extract_added_tokens(json);

        Self {
            chat_template,
            eos_tokens,
            bos_token,
            pad_token,
            unk_token,
            add_bos_token: prepend_bos,
            add_eos_token: append_eos,
            model_max_length,
            added_tokens,
        }
    }

    /// Read and parse configuration from a file path.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] or IO error if reading or parsing fails.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let json = crate::json_io::read_json(path)?;
        Ok(Self::from_json(&json))
    }

    /// Resolve string token names to numeric IDs using a vocabulary lookup.
    #[must_use]
    pub fn resolve_eos_ids<V: crate::special_tokens::VocabLookup + ?Sized>(
        &self,
        vocab: &V,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        for s in &self.eos_tokens {
            if let Some(id) = vocab.get_token_id(s) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            } else if let Some(info) = self.added_tokens.get(s)
                && !ids.contains(&info.id)
            {
                ids.push(info.id);
            }
        }
        ids
    }
}

/// Origin format and file path of a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerSource {
    /// Tokenizer defined by a `tokenizer.json` configuration file.
    TokenizerJson(std::path::PathBuf),
    /// Tokenizer vocabulary embedded within a GGUF checkpoint or vocab file.
    GgufVocab(std::path::PathBuf),
}

impl TokenizerSource {
    /// Return the underlying filesystem path.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::TokenizerJson(p) | Self::GgufVocab(p) => p.as_path(),
        }
    }

    /// Discover and resolve a [`TokenizerSource`] from a file or directory path.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if no valid tokenizer source can be discovered.
    pub fn discover(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.is_file() {
            if p.extension().is_some_and(|e| e == "json")
                || p.file_name().is_some_and(|f| f == "tokenizer.json")
            {
                return Ok(Self::TokenizerJson(p.to_path_buf()));
            }
            if p.extension().is_some_and(|e| e == "gguf") {
                return Ok(Self::GgufVocab(p.to_path_buf()));
            }
            return Err(flm_common::Error::Config(format!(
                "Unrecognized tokenizer file format: '{}'",
                p.display()
            )));
        }
        if p.is_dir() {
            let json_path = p.join("tokenizer.json");
            if json_path.is_file() {
                return Ok(Self::TokenizerJson(json_path));
            }
            match std::fs::read_dir(p) {
                Ok(entries) => {
                    for entry in entries.flatten() {
                        let entry_path = entry.path();
                        if entry_path.is_file()
                            && entry_path.extension().is_some_and(|e| e == "gguf")
                        {
                            return Ok(Self::GgufVocab(entry_path));
                        }
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, "reading tokenizer directory failed");
                }
            }
            return Err(flm_common::Error::Config(format!(
                "No tokenizer.json or .gguf vocabulary found in directory '{}'",
                p.display()
            )));
        }
        Err(flm_common::Error::Config(format!(
            "Tokenizer path does not exist: '{}'",
            p.display()
        )))
    }

    /// Load and instantiate the [`crate::bpe_constants::Tokenizer`] for this source.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if reading, parsing, or construction fails.
    pub fn load(&self) -> Result<std::sync::Arc<dyn crate::bpe_constants::Tokenizer>> {
        match self {
            Self::TokenizerJson(path) => crate::load_tokenizer_from_file(path),
            Self::GgufVocab(path) => crate::gguf_vocab::load_tokenizer_from_gguf_file(path),
        }
    }
}
