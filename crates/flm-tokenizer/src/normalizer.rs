//! Typed normalizer implementation supporting Replace, Prepend, Sequence, and Precompiled forms.

use flm_common::{Error, Result};
use serde_json::Value;

use crate::schema::NormalizerConfig;

/// `SentencePiece` whitespace replacement character (U+2581 ' ').
pub const SPIECE_UNDERLINE: char = '\u{2581}';
/// Standard ASCII space character.
pub const ASCII_SPACE_CHAR: char = ' ';

/// Normalizer type tag: Replace.
const TAG_REPLACE: &str = "Replace";
/// Normalizer type tag: Prepend.
const TAG_PREPEND: &str = "Prepend";
/// Normalizer type tag: Sequence.
const TAG_SEQUENCE: &str = "Sequence";
/// Normalizer type tag: Precompiled.
const TAG_PRECOMPILED: &str = "Precompiled";

/// JSON field: type.
const KEY_TYPE: &str = "type";
/// JSON field: pattern.
const KEY_PATTERN: &str = "pattern";
/// JSON field: content.
const KEY_CONTENT: &str = "content";
/// JSON field: prepend.
const KEY_PREPEND: &str = "prepend";
/// JSON field: normalizers.
const KEY_NORMALIZERS: &str = "normalizers";
/// JSON field: `precompiled_charsmap`.
const KEY_PRECOMPILED_CHARSMAP: &str = "precompiled_charsmap";
/// JSON pattern tag: String.
const KEY_STRING_TAG: &str = "String";
/// JSON pattern tag: Regex.
const KEY_REGEX_TAG: &str = "Regex";

/// Extra capacity buffer for text normalization expansions.
const EXTRA_CAPACITY_SLACK: usize = 8;

/// Typed normalizer representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Normalizer {
    /// String pattern replacement.
    Replace {
        /// Pattern to match and replace.
        pattern: String,
        /// Replacement content string.
        content: String,
    },
    /// Prepend a prefix to the text.
    Prepend {
        /// Prefix string to prepend.
        prepend: String,
    },
    /// Sequence of normalizers applied sequentially.
    Sequence(Vec<Self>),
    /// `SentencePiece` precompiled charsmap.
    Precompiled {
        /// Optional precompiled charsmap payload.
        charsmap: Option<String>,
    },
}

impl Normalizer {
    /// Construct a [`Normalizer`] from [`NormalizerConfig`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the configuration variant is unsupported or unknown.
    pub fn from_config(config: &NormalizerConfig) -> Result<Self> {
        match config {
            NormalizerConfig::Replace { pattern, content } => Ok(Self::Replace {
                pattern: pattern.as_str().to_owned(),
                content: content.clone(),
            }),
            NormalizerConfig::Prepend { prepend } => Ok(Self::Prepend {
                prepend: prepend.clone(),
            }),
            NormalizerConfig::Sequence { normalizers } => {
                let steps = normalizers
                    .iter()
                    .map(Self::from_config)
                    .collect::<Result<Vec<Self>>>()?;
                Ok(Self::Sequence(steps))
            }
            NormalizerConfig::Precompiled {
                precompiled_charsmap,
            } => Ok(Self::Precompiled {
                charsmap: Some(precompiled_charsmap.clone()),
            }),
            other => Err(Error::Config(format!(
                "Unsupported normalizer specification variant: {other:?}"
            ))),
        }
    }

    /// Construct a [`Normalizer`] from a [`serde_json::Value`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the JSON is malformed or the normalizer type is unknown.
    pub fn from_json(val: &Value) -> Result<Self> {
        let type_str = val.get(KEY_TYPE).and_then(Value::as_str).ok_or_else(|| {
            Error::Config("Missing or non-string 'type' in normalizer JSON".to_owned())
        })?;

        match type_str {
            TAG_REPLACE => {
                let pattern_val = val.get(KEY_PATTERN).ok_or_else(|| {
                    Error::Config("Missing 'pattern' in Replace normalizer".to_owned())
                })?;
                let pattern = if let Some(s) = pattern_val.as_str() {
                    s.to_owned()
                } else if let Some(s) = pattern_val.get(KEY_STRING_TAG).and_then(Value::as_str) {
                    s.to_owned()
                } else if let Some(s) = pattern_val.get(KEY_REGEX_TAG).and_then(Value::as_str) {
                    s.to_owned()
                } else {
                    return Err(Error::Config(format!(
                        "Invalid 'pattern' representation in Replace normalizer: {pattern_val}"
                    )));
                };
                let content = val
                    .get(KEY_CONTENT)
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::Config("Missing 'content' in Replace normalizer".to_owned())
                    })?
                    .to_owned();
                Ok(Self::Replace { pattern, content })
            }
            TAG_PREPEND => {
                let prepend = val
                    .get(KEY_PREPEND)
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::Config("Missing 'prepend' in Prepend normalizer".to_owned())
                    })?
                    .to_owned();
                Ok(Self::Prepend { prepend })
            }
            TAG_SEQUENCE => {
                let norm_arr = val
                    .get(KEY_NORMALIZERS)
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        Error::Config(
                            "Missing 'normalizers' array in Sequence normalizer".to_owned(),
                        )
                    })?;
                let steps = norm_arr
                    .iter()
                    .map(Self::from_json)
                    .collect::<Result<Vec<Self>>>()?;
                Ok(Self::Sequence(steps))
            }
            TAG_PRECOMPILED => {
                let charsmap = val
                    .get(KEY_PRECOMPILED_CHARSMAP)
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                Ok(Self::Precompiled { charsmap })
            }
            other => Err(Error::Config(format!(
                "Unknown or unsupported normalizer type: '{other}'"
            ))),
        }
    }

    /// Normalize `text` writing the result into `out`.
    pub fn normalize(&self, text: &str, out: &mut String) {
        match self {
            Self::Replace { pattern, content } => {
                out.push_str(&text.replace(pattern, content));
            }
            Self::Prepend { prepend } => {
                if !text.starts_with(prepend) {
                    out.push_str(prepend);
                }
                out.push_str(text);
            }
            Self::Sequence(seq) => {
                let mut cur = text.to_owned();
                for step in seq {
                    let mut next =
                        String::with_capacity(cur.len().saturating_add(EXTRA_CAPACITY_SLACK));
                    step.normalize(&cur, &mut next);
                    cur = next;
                }
                out.push_str(&cur);
            }
            Self::Precompiled { .. } => {
                for ch in text.chars() {
                    if ch == ASCII_SPACE_CHAR {
                        out.push(SPIECE_UNDERLINE);
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
    }

    /// Normalize `text` and return the owned [`String`].
    #[must_use]
    pub fn normalize_str(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len().saturating_add(EXTRA_CAPACITY_SLACK));
        self.normalize(text, &mut out);
        out
    }
}
