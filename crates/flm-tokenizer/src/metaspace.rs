//! `SentencePiece`-style word-boundary marking as Hugging Face's `Metaspace` pre-tokenizer defines it.
//!
//! `Metaspace` turns every space into `▁` and may also put one in front of the text, so that a
//! word is spelled the same at the start of a prompt as in the middle of one. Where that extra
//! `▁` goes is up to `prepend_scheme`; `split` decides whether merges may cross word boundaries.

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::{MetaspaceConfig, PreTokenizerConfig};

/// Marker character (`▁`, U+2581) standing for a space in `SentencePiece` vocabularies.
pub(crate) const METASPACE_CHAR: char = '\u{2581}';

/// Where a `▁` is put in front of text that does not already start with one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrependScheme {
    /// Only at the very start of the input, not after an added token.
    First,
    /// At the start of the input and after every added token.
    #[default]
    Always,
    /// Nowhere.
    Never,
}

impl PrependScheme {
    /// Whether a segment that `starts_input` (or follows an added token) gets a leading `▁`.
    #[must_use]
    pub const fn prepends(self, starts_input: bool) -> bool {
        match self {
            Self::First => starts_input,
            Self::Always => true,
            Self::Never => false,
        }
    }
}

/// Resolved `Metaspace` behaviour of a tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaspaceRule {
    /// Where a leading `▁` is added.
    pub prepend: PrependScheme,
    /// Whether text is cut before every `▁`, so that no merge crosses a word boundary.
    pub split: bool,
}

/// Set in `.flmtok` flags whenever a [`MetaspaceRule`] was recorded.
const FLAG_RULE_RECORDED: u32 = 1 << 2;
/// `.flmtok` flag for [`PrependScheme::First`].
const FLAG_PREPEND_FIRST: u32 = 1 << 3;
/// `.flmtok` flag for [`PrependScheme::Always`].
const FLAG_PREPEND_ALWAYS: u32 = 1 << 4;
/// `.flmtok` flag for [`MetaspaceRule::split`].
const FLAG_SPLIT: u32 = 1 << 5;

impl MetaspaceRule {
    /// Spaces become `▁` and nothing else changes, for tokenizers that declare no `Metaspace` step.
    pub const VERBATIM: Self = Self {
        prepend: PrependScheme::Never,
        split: false,
    };

    /// Encode as `.flmtok` header flag bits.
    pub(crate) const fn to_flags(self) -> u32 {
        let prepend = match self.prepend {
            PrependScheme::First => FLAG_PREPEND_FIRST,
            PrependScheme::Always => FLAG_PREPEND_ALWAYS,
            PrependScheme::Never => 0,
        };
        let split = if self.split { FLAG_SPLIT } else { 0 };
        FLAG_RULE_RECORDED | prepend | split
    }

    /// Decode `.flmtok` header flag bits; `None` for a file written before the rule was recorded.
    pub(crate) const fn from_flags(flags: u32) -> Option<Self> {
        if flags & FLAG_RULE_RECORDED == 0 {
            return None;
        }
        let prepend = if flags & FLAG_PREPEND_FIRST != 0 {
            PrependScheme::First
        } else if flags & FLAG_PREPEND_ALWAYS != 0 {
            PrependScheme::Always
        } else {
            PrependScheme::Never
        };
        Some(Self {
            prepend,
            split: flags & FLAG_SPLIT != 0,
        })
    }
}

impl MetaspaceConfig {
    /// Resolve the declared fields, including the older `add_prefix_space` spelling.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `add_prefix_space: false` contradicts `prepend_scheme`.
    pub fn rule(&self) -> Result<MetaspaceRule> {
        let prepend = match (self.prepend_scheme, self.add_prefix_space) {
            (Some(scheme @ (PrependScheme::First | PrependScheme::Always)), Some(false)) => {
                return Err(Error::Config(format!(
                    "Metaspace declares add_prefix_space: false with prepend_scheme {scheme:?}"
                )));
            }
            (Some(scheme), _) => scheme,
            (None, Some(false)) => PrependScheme::Never,
            (None, Some(true) | None) => PrependScheme::Always,
        };
        Ok(MetaspaceRule {
            prepend,
            split: self.split != Some(false),
        })
    }
}

impl PreTokenizerConfig {
    /// The rule of the first `Metaspace` step, looking inside sequences.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if that step contradicts itself.
    pub fn metaspace_rule(&self) -> Result<Option<MetaspaceRule>> {
        match self {
            Self::Metaspace(config) => config.rule().map(Some),
            Self::Sequence { pretokenizers } => {
                for step in pretokenizers {
                    if let Some(rule) = step.metaspace_rule()? {
                        return Ok(Some(rule));
                    }
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }
}
