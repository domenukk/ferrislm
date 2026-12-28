//! Typed deserialization schema for `tokenizer.json` (`docs/design/multimodal_tokenizer.md` §3.1).
//!
//! Replaces manual `serde_json::Value` parsing with strongly typed structures.
//! Uses `#[serde(tag = "type")]` enums for `model`, `pre_tokenizer`, `normalizer`,
//! `decoder`, and `post_processor`. Unknown variants produce [`Error::Config`]
//! explicitly naming the unsupported value.

use std::collections::HashMap;

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::PrependScheme;

/// Canonical `o200k_base` / `GPT-4o` / `Inkling-2` BPE pre-tokenizer regex variants.
const O200K_BASE_REGEX_PATTERNS: &[&str] = &[
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?+[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*+[\p{Ll}\p{Lm}\p{Lo}\p{M}]++(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?+[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]++[\p{Ll}\p{Lm}\p{Lo}\p{M}]*+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n/]*|\s*[\r\n]|\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\\s+(?!\S)|\s+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+'(?i:[sdmt]|ll|ve|re)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*'(?i:[sdmt]|ll|ve|re)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// Split pattern of Mistral's Tekken tokenizers: `o200k_base` words without contraction suffixes,
/// and digits one at a time.
const TEKKEN_REGEX_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Strongly-typed pre-tokenizer kind registered and keyed by exact regex string or architecture tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PreTokenizerKind {
    /// GPT-4 / Qwen2 / Qwen3 / Bailing pre-tokenizer.
    Cl100k,
    /// Llama-3 pre-tokenizer with 1–3 digit grouping (`\p{N}{1,3}`).
    Llama3,
    /// Classic GPT-2 pre-tokenizer.
    Gpt2,
    /// `DeepSeek` pre-tokenizer family (DeepSeek-LLM, DeepSeek-Coder, DeepSeek-V3).
    DeepSeek,
    /// DeepSeek-V3 pre-tokenizer alias.
    DeepSeekV3,
    /// `SentencePiece` Metaspace pre-tokenizer.
    Metaspace,
    /// Byte-level pre-tokenization.
    ByteLevel,
    /// BERT pre-tokenizer (whitespace and punctuation splitting).
    Bert,
    /// Standard whitespace splitting.
    Whitespace,
    /// Whitespace split variant.
    WhitespaceSplit,
    /// Punctuation pre-tokenizer.
    Punctuation,
    /// Digits pre-tokenizer.
    Digits,
    /// Regex/pattern split pre-tokenizer.
    Split,
    /// Sequential composition pre-tokenizer.
    Sequence,
    /// Qwen pre-tokenizer family.
    Qwen,
    /// Gemma pre-tokenizer family.
    Gemma,
    /// Falcon pre-tokenizer.
    Falcon,
    /// `StarCoder` pre-tokenizer.
    StarCoder,
    /// Refact pre-tokenizer.
    Refact,
    /// Command-R pre-tokenizer.
    CommandR,
    /// MPT pre-tokenizer.
    Mpt,
    /// `SmolLM` pre-tokenizer.
    SmolLM,
    /// Poro pre-tokenizer.
    Poro,
    /// `ChatGLM` pre-tokenizer.
    ChatGlm,
    /// Viking pre-tokenizer.
    Viking,
    /// Tekken pre-tokenizer.
    Tekken,
    /// Chameleon pre-tokenizer.
    Chameleon,
    /// GPT-4o pre-tokenizer.
    Gpt4o,
}

impl PreTokenizerKind {
    /// Convert [`PreTokenizerKind`] to a stable numeric discriminant for binary precompiled storage.
    #[inline]
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Cl100k => 0,
            Self::Llama3 => 1,
            Self::Gpt2 => 2,
            Self::DeepSeekV3 => 3,
            Self::Metaspace => 4,
            Self::DeepSeek => 5,
            Self::ByteLevel => 6,
            Self::Bert => 7,
            Self::Whitespace => 8,
            Self::WhitespaceSplit => 9,
            Self::Punctuation => 10,
            Self::Digits => 11,
            Self::Split => 12,
            Self::Sequence => 13,
            Self::Qwen => 14,
            Self::Gemma => 15,
            Self::Falcon => 16,
            Self::StarCoder => 17,
            Self::Refact => 18,
            Self::CommandR => 19,
            Self::Mpt => 20,
            Self::SmolLM => 21,
            Self::Poro => 22,
            Self::ChatGlm => 23,
            Self::Viking => 24,
            Self::Tekken => 25,
            Self::Chameleon => 26,
            Self::Gpt4o => 27,
        }
    }

    /// Convert from a numeric discriminant to [`PreTokenizerKind`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `val` is not a valid [`PreTokenizerKind`] discriminant.
    pub fn from_u32(val: u32) -> Result<Self> {
        match val {
            0 => Ok(Self::Cl100k),
            1 => Ok(Self::Llama3),
            2 => Ok(Self::Gpt2),
            3 => Ok(Self::DeepSeekV3),
            4 => Ok(Self::Metaspace),
            5 => Ok(Self::DeepSeek),
            6 => Ok(Self::ByteLevel),
            7 => Ok(Self::Bert),
            8 => Ok(Self::Whitespace),
            9 => Ok(Self::WhitespaceSplit),
            10 => Ok(Self::Punctuation),
            11 => Ok(Self::Digits),
            12 => Ok(Self::Split),
            13 => Ok(Self::Sequence),
            14 => Ok(Self::Qwen),
            15 => Ok(Self::Gemma),
            16 => Ok(Self::Falcon),
            17 => Ok(Self::StarCoder),
            18 => Ok(Self::Refact),
            19 => Ok(Self::CommandR),
            20 => Ok(Self::Mpt),
            21 => Ok(Self::SmolLM),
            22 => Ok(Self::Poro),
            23 => Ok(Self::ChatGlm),
            24 => Ok(Self::Viking),
            25 => Ok(Self::Tekken),
            26 => Ok(Self::Chameleon),
            27 => Ok(Self::Gpt4o),
            _ => Err(Error::Config(format!(
                "Unknown PreTokenizerKind discriminant: {val}"
            ))),
        }
    }

    /// Resolve `PreTokenizerKind` from a GGUF `tokenizer.ggml.pre` metadata string.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `pre` is unsupported.
    pub fn from_ggml_pre(pre: &str) -> Result<Self> {
        let trimmed = pre.trim();
        match trimmed {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "lfm2"
            | "jina-v5-nano" | "minicpm5" => Ok(Self::Llama3),
            "deepseek-llm" | "deepseek-coder" => Ok(Self::DeepSeek),
            "deepseek-v3" => Ok(Self::DeepSeekV3),
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "megrez" | "qwen" | "qwen3" => {
                Ok(Self::Qwen)
            }
            "qwen35" | "qwen3.5" | "qwen3_5" => Ok(Self::Qwen),
            "gemma4" | "gemma3" | "gemma2" | "gemma" | "granite-embed-multi-311m" => {
                Ok(Self::Gemma)
            }
            "gpt-2" | "gpt2" | "phi-2" | "phi3" | "phi-3" | "phi4" | "phi-4" | "jina-es"
            | "jina-de" | "gigachat" | "jina-v2-es" | "jina-v2-de" | "a.x-4.0" | "mellum"
            | "modern-bert" | "jina-v1-en" | "jina-v2-code" | "roberta-bpe" | "exaone4" => {
                Ok(Self::Gpt2)
            }
            "falcon" => Ok(Self::Falcon),
            "starcoder" => Ok(Self::StarCoder),
            "refact" => Ok(Self::Refact),
            "command-r" => Ok(Self::CommandR),
            "mpt" => Ok(Self::Mpt),
            "smollm" => Ok(Self::SmolLM),
            "glm4" | "glm-4" | "glm5" | "glm-5" | "chatglm-bpe" => Ok(Self::ChatGlm),
            "viking" => Ok(Self::Viking),
            "tekken" | "pixtral" => Ok(Self::Tekken),
            "chameleon" => Ok(Self::Chameleon),
            "gpt-4o" | "o200k" | "o200k_base" | "llama4" | "kimi-k2" | "kimi_k2" | "kanana2"
            | "talkie" | "inkling2" => Ok(Self::Gpt4o),
            "whitespace" => Ok(Self::Whitespace),
            "bert" => Ok(Self::Bert),
            "default" => Ok(Self::Cl100k),
            other => Err(Error::Config(format!(
                "Unsupported tokenizer.ggml.pre architecture: '{other}'"
            ))),
        }
    }

    /// Lookup a registered pre-tokenizer kind by its exact regex pattern string from `tokenizer.json`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] naming the unlisted regex if not found in the registry.
    pub fn from_regex(regex: &str) -> Result<Self> {
        let trimmed = regex.trim();

        // Cl100k regex variants (GPT-4, Qwen2, Qwen3, Qwen3.5, Bailing)
        if trimmed
            == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        {
            return Ok(Self::Cl100k);
        }

        // Llama-3 / MiniCPM5 regex variants (includes \p{N}{1,3} digit grouping)
        if trimmed == r"\p{N}{1,3}"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            || trimmed
                == r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        {
            return Ok(Self::Llama3);
        }

        // GPT-2 regex variants
        if trimmed == r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
            || trimmed
                == r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\\s+"
        {
            return Ok(Self::Gpt2);
        }

        // DeepSeek-V3 regex variants
        if trimmed == r"[\r\n\s]+|[^\r\n\s\p{L}\p{N}]+|\p{N}{1,3}|\p{L}+"
            || trimmed == r"[\r\n\\s]+|[^\r\n\\s\p{L}\p{N}]+|\p{N}{1,3}|\p{L}+"
            || trimmed
                == r"[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            || trimmed
                == r"[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\\s+(?!\S)|\s+"
            || trimmed
                == r"[\r\n]|\\s?[一-龥ࠀ-一가-퟿]+|\\s?\\p{L}+|\\s?\\p{P}+|\\p{N}{1,3}|\\s+(?!\\S)|\\s+"
            || trimmed == r"[\r\n]|\s?[一-龥ࠀ-一가-퟿]+|\s?\p{L}+|\s?\p{P}+|\p{N}{1,3}|\s+(?!\S)|\s+"
        {
            return Ok(Self::DeepSeekV3);
        }

        // OpenAI o200k_base / GPT-4o / Inkling-2 regex variants
        if O200K_BASE_REGEX_PATTERNS.contains(&trimmed) {
            return Ok(Self::Gpt4o);
        }

        if trimmed == TEKKEN_REGEX_PATTERN {
            return Ok(Self::Tekken);
        }

        // Metaspace variants (including Gemma / SentencePiece Split on " " or "▁")
        if regex == " " || regex == "\u{2581}" || trimmed == "Metaspace" || trimmed == r"\s+" {
            return Ok(Self::Metaspace);
        }

        Err(Error::Config(format!(
            "Unsupported pre-tokenizer regex: '{regex}'"
        )))
    }

    /// Split `text` into an iterator of borrowed string slices using the ASCII fast path.
    #[inline]
    #[must_use]
    pub const fn pre_tokens(self, text: &str) -> crate::pre_tokenizer::PreTokens<'_> {
        crate::pre_tokenizer::PreTokens::new(text, self)
    }

    /// Split `text` into an iterator of borrowed string slices using the reference scalar splitter.
    #[inline]
    #[must_use]
    pub const fn pre_tokens_scalar(self, text: &str) -> crate::pre_tokenizer::ScalarPreTokens<'_> {
        crate::pre_tokenizer::ScalarPreTokens::new(text, self)
    }

    /// Alias for [`Self::pre_tokens`].
    #[inline]
    #[must_use]
    pub const fn split(self, text: &str) -> crate::pre_tokenizer::PreTokens<'_> {
        self.pre_tokens(text)
    }
}

/// Pattern representation used in `Split` and `Replace` rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PatternConfig {
    /// Regular expression pattern.
    Regex(String),
    /// Plain string pattern.
    String(String),
}

impl PatternConfig {
    /// Return the pattern string.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Regex(s) | Self::String(s) => s.as_str(),
        }
    }
}

/// A BPE merge rule representation (string `"left right"` or pair `["left", "right"]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MergeRule {
    /// Single space-delimited string `"t h"`.
    String(String),
    /// Two-element array `["t", "h"]`.
    Pair(String, String),
}

impl MergeRule {
    /// Extract the left and right token strings of the merge pair.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if the string form lacks a space delimiter.
    pub fn split_pair(&self) -> Result<(&str, &str)> {
        match self {
            Self::String(s) => s.split_once(' ').ok_or_else(|| {
                Error::Config(format!(
                    "Malformed BPE merge rule (missing space delimiter): '{s}'"
                ))
            }),
            Self::Pair(left, right) => Ok((left.as_str(), right.as_str())),
        }
    }
}

/// Model configuration within `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ModelConfig {
    /// Byte-Pair Encoding model.
    #[serde(rename = "BPE")]
    Bpe(BpeModelConfig),
    /// Unigram model (`SentencePiece` style).
    #[serde(rename = "Unigram")]
    Unigram(UnigramModelConfig),
    /// `WordPiece` model (BERT family).
    #[serde(rename = "WordPiece")]
    WordPiece(WordPieceModelConfig),
    /// RWKV trie tokenizer model.
    #[serde(rename = "RWKV")]
    Rwkv(RwkvModelConfig),
}

/// RWKV-specific model configuration fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RwkvModelConfig {
    /// Vocabulary mapping token string to numeric token ID.
    pub vocab: HashMap<String, u32>,
}

/// BPE-specific model configuration fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BpeModelConfig {
    /// Dropout probability if specified.
    #[serde(default)]
    pub dropout: Option<f32>,
    /// Unknown token string representation.
    #[serde(default)]
    pub unk_token: Option<String>,
    /// Continuing subword prefix.
    #[serde(default)]
    pub continuing_subword_prefix: Option<String>,
    /// End of word suffix.
    #[serde(default)]
    pub end_of_word_suffix: Option<String>,
    /// Fuse unk tokens.
    #[serde(default)]
    pub fuse_unk: Option<bool>,
    /// Byte fallback flag.
    #[serde(default)]
    pub byte_fallback: Option<bool>,
    /// Ignore merges flag.
    #[serde(default)]
    pub ignore_merges: Option<bool>,
    /// Vocabulary mapping token string to numeric token ID.
    pub vocab: HashMap<String, u32>,
    /// Merge rules in merge priority order.
    pub merges: Vec<MergeRule>,
}

/// Unigram-specific model configuration fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnigramModelConfig {
    /// Optional unknown token ID.
    #[serde(default)]
    pub unk_id: Option<u32>,
    /// Optional byte fallback flag.
    #[serde(default)]
    pub byte_fallback: Option<bool>,
    /// Vocabulary pieces with their log-probability scores.
    pub vocab: Vec<(String, f64)>,
}

/// `WordPiece`-specific model configuration fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordPieceModelConfig {
    /// Unknown token string representation.
    #[serde(default)]
    pub unk_token: Option<String>,
    /// Continuing subword prefix (typically `"##"`).
    #[serde(default)]
    pub continuing_subword_prefix: Option<String>,
    /// Maximum character length per word before fallback.
    #[serde(default)]
    pub max_input_chars_per_word: Option<usize>,
    /// Vocabulary mapping token string to numeric token ID.
    pub vocab: HashMap<String, u32>,
}

/// Pre-tokenizer configuration tagged by `type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PreTokenizerConfig {
    /// Sequential composition of multiple pre-tokenizers.
    Sequence {
        /// Ordered pre-tokenizers.
        pretokenizers: Vec<Self>,
    },
    /// Split based on regex or string pattern.
    Split(SplitPreTokenizerConfig),
    /// Byte-level pre-tokenization.
    ByteLevel(ByteLevelConfig),
    /// Metaspace pre-tokenization.
    Metaspace(MetaspaceConfig),
    /// Digits pre-tokenization.
    Digits(DigitsConfig),
    /// Standard whitespace splitting.
    Whitespace,
    /// Whitespace split variant.
    WhitespaceSplit,
    /// Punctuation pre-tokenizer.
    Punctuation,
    /// BERT pre-tokenizer (whitespace and punctuation splitting).
    #[serde(alias = "Bert")]
    BertPreTokenizer,
}

impl PreTokenizerConfig {
    /// Resolve the effective [`PreTokenizerKind`] from this pre-tokenizer configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if a regex pattern is unlisted or configuration is unknown.
    pub fn resolve_kind(&self) -> Result<PreTokenizerKind> {
        match self {
            Self::ByteLevel(_) => Ok(PreTokenizerKind::ByteLevel),
            Self::BertPreTokenizer => Ok(PreTokenizerKind::Bert),
            Self::Metaspace(_) => Ok(PreTokenizerKind::Metaspace),
            Self::Whitespace => Ok(PreTokenizerKind::Whitespace),
            Self::WhitespaceSplit => Ok(PreTokenizerKind::WhitespaceSplit),
            Self::Punctuation => Ok(PreTokenizerKind::Punctuation),
            Self::Digits(_) => Ok(PreTokenizerKind::Digits),
            Self::Split(split) => PreTokenizerKind::from_regex(split.pattern.as_str()),
            Self::Sequence { pretokenizers } => {
                if pretokenizers.is_empty() {
                    return Err(Error::Config(
                        "Empty pre-tokenizer sequence configuration".to_owned(),
                    ));
                }
                for p in pretokenizers {
                    if let Self::Split(split) = p {
                        return PreTokenizerKind::from_regex(split.pattern.as_str());
                    }
                    if let Self::Sequence { .. } = p {
                        match p.resolve_kind() {
                            Ok(kind) => return Ok(kind),
                            Err(err) => {
                                tracing::trace!(error = %err, "nested sequence item did not resolve");
                            }
                        }
                    }
                }
                for p in pretokenizers {
                    if let Self::Metaspace(_) = p {
                        return Ok(PreTokenizerKind::Metaspace);
                    }
                }
                for p in pretokenizers {
                    if matches!(p, Self::BertPreTokenizer) {
                        return Ok(PreTokenizerKind::Bert);
                    }
                }
                for p in pretokenizers {
                    if let Self::ByteLevel(_) = p {
                        return Ok(PreTokenizerKind::ByteLevel);
                    }
                }
                for p in pretokenizers {
                    if matches!(p, Self::Whitespace) {
                        return Ok(PreTokenizerKind::Whitespace);
                    }
                    if matches!(p, Self::WhitespaceSplit) {
                        return Ok(PreTokenizerKind::WhitespaceSplit);
                    }
                    if matches!(p, Self::Punctuation) {
                        return Ok(PreTokenizerKind::Punctuation);
                    }
                    if let Self::Digits(_) = p {
                        return Ok(PreTokenizerKind::Digits);
                    }
                }
                Err(Error::Config(format!(
                    "Unrecognized or unsupported pre-tokenizer sequence: {pretokenizers:?}"
                )))
            }
        }
    }
}

/// Configuration for split pre-tokenizers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitPreTokenizerConfig {
    /// Pattern to split against.
    pub pattern: PatternConfig,
    /// Split behavior (e.g. `"Isolated"`, `"MergedWithPrevious"`, etc.).
    #[serde(default)]
    pub behavior: Option<String>,
    /// Whether to invert the match.
    #[serde(default)]
    pub invert: Option<bool>,
}

/// Configuration for byte-level pre-tokenization and post-processing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteLevelConfig {
    /// Whether to add a prefix space.
    #[serde(default)]
    pub add_prefix_space: Option<bool>,
    /// Whether to trim offsets.
    #[serde(default)]
    pub trim_offsets: Option<bool>,
    /// Whether to use the internal byte-level regex.
    #[serde(default)]
    pub use_regex: Option<bool>,
}

/// Configuration for metaspace pre-tokenization and decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetaspaceConfig {
    /// Replacement character (typically U+2581 ' ').
    #[serde(default)]
    pub replacement: Option<char>,
    /// Whether to add prefix space.
    #[serde(default)]
    pub add_prefix_space: Option<bool>,
    /// Where a leading replacement character is added; supersedes `add_prefix_space`.
    #[serde(default)]
    pub prepend_scheme: Option<PrependScheme>,
    /// Whether to cut the text before every replacement character (default: yes).
    #[serde(default)]
    pub split: Option<bool>,
}

/// Configuration for digit splitting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DigitsConfig {
    /// Whether to split individual digits.
    #[serde(default)]
    pub individual_digits: Option<bool>,
}

/// Normalizer configuration tagged by `type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum NormalizerConfig {
    /// Sequence of normalizers applied in order.
    Sequence {
        /// Normalizer pipeline.
        normalizers: Vec<Self>,
    },
    /// Unicode Normalization Form C.
    NFC,
    /// Unicode Normalization Form KC.
    NFKC,
    /// Unicode Normalization Form D.
    NFD,
    /// Unicode Normalization Form KD.
    NFKD,
    /// Pattern replacement.
    Replace {
        /// Pattern to replace.
        pattern: PatternConfig,
        /// Replacement content.
        content: String,
    },
    /// Prepend a prefix.
    Prepend {
        /// String to prepend.
        prepend: String,
    },
    /// Strip whitespace.
    Strip {
        /// Strip left.
        strip_left: bool,
        /// Strip right.
        strip_right: bool,
    },
    /// Convert to lowercase.
    Lowercase,
    /// Precompiled charsmap.
    Precompiled {
        /// Precompiled charsmap string.
        precompiled_charsmap: String,
    },
    /// BERT normalizer (cleaning, CJK spacing, accent stripping, lowercasing).
    BertNormalizer {
        /// Whether to clean text.
        #[serde(default)]
        clean_text: Option<bool>,
        /// Whether to handle CJK characters.
        #[serde(default)]
        handle_chinese_chars: Option<bool>,
        /// Whether to strip accents.
        #[serde(default)]
        strip_accents: Option<bool>,
        /// Whether to lowercase text.
        #[serde(default)]
        lowercase: Option<bool>,
    },
}

/// Decoder configuration tagged by `type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DecoderConfig {
    /// Byte-level decoder.
    ByteLevel(ByteLevelConfig),
    /// Metaspace decoder.
    Metaspace(MetaspaceConfig),
    /// Byte-fallback decoder.
    ByteFallback,
    /// Fuse token pieces.
    Fuse,
    /// Strip characters.
    Strip {
        /// Content string.
        content: String,
        /// Start index.
        start: usize,
        /// Stop index.
        stop: usize,
    },
    /// Pattern replacement decoder.
    Replace {
        /// Pattern to match.
        pattern: PatternConfig,
        /// Replacement content.
        content: String,
    },
    /// Sequence of decoders.
    Sequence {
        /// Ordered decoders.
        decoders: Vec<Self>,
    },
}

/// Post-processor configuration tagged by `type`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PostProcessorConfig {
    /// Byte-level post-processor.
    ByteLevel(ByteLevelConfig),
    /// Template processing (e.g. adding special tokens like `[CLS]`, `[SEP]`).
    TemplateProcessing {
        /// Single sequence template.
        #[serde(default)]
        single: Option<Vec<serde_json::Value>>,
        /// Pair sequence template.
        #[serde(default)]
        pair: Option<Vec<serde_json::Value>>,
        /// Special token definitions.
        #[serde(default)]
        special_tokens: Option<HashMap<String, serde_json::Value>>,
    },
    /// Sequence of post-processors.
    Sequence {
        /// Ordered processors.
        processors: Vec<Self>,
    },
}

impl PostProcessorConfig {
    /// Returns `true` if `TemplateProcessing` prepends a special token before sequence `A`.
    #[must_use]
    pub fn adds_bos_token(&self) -> bool {
        match self {
            Self::TemplateProcessing {
                single: Some(items),
                ..
            } => items
                .first()
                .is_some_and(|first| first.get("SpecialToken").is_some()),
            Self::Sequence { processors } => processors.iter().any(Self::adds_bos_token),
            Self::ByteLevel(_) | Self::TemplateProcessing { single: None, .. } => false,
        }
    }
}

/// Added token entry in `tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedTokenEntry {
    /// Numeric token ID.
    pub id: u32,
    /// Token string content.
    pub content: String,
    /// Single word matching flag.
    #[serde(default)]
    pub single_word: Option<bool>,
    /// Left-strip whitespace flag.
    #[serde(default)]
    pub lstrip: Option<bool>,
    /// Right-strip whitespace flag.
    #[serde(default)]
    pub rstrip: Option<bool>,
    /// Normalized flag.
    #[serde(default)]
    pub normalized: Option<bool>,
    /// Special token flag.
    #[serde(default)]
    pub special: Option<bool>,
}

/// Root strongly-typed schema for `tokenizer.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerJson {
    /// Schema version (e.g. `"1.0"`).
    #[serde(default)]
    pub version: Option<String>,
    /// Truncation configuration.
    #[serde(default)]
    pub truncation: Option<serde_json::Value>,
    /// Padding configuration.
    #[serde(default)]
    pub padding: Option<serde_json::Value>,
    /// Explicit added/special token list.
    #[serde(default)]
    pub added_tokens: Vec<AddedTokenEntry>,
    /// Optional normalizer configuration.
    #[serde(default)]
    pub normalizer: Option<NormalizerConfig>,
    /// Optional pre-tokenizer configuration.
    #[serde(default)]
    pub pre_tokenizer: Option<PreTokenizerConfig>,
    /// Optional post-processor configuration.
    #[serde(default)]
    pub post_processor: Option<PostProcessorConfig>,
    /// Optional decoder configuration.
    #[serde(default)]
    pub decoder: Option<DecoderConfig>,
    /// Model vocabulary and merge specification.
    pub model: ModelConfig,
}

impl std::str::FromStr for TokenizerJson {
    type Err = Error;

    fn from_str(json_str: &str) -> Result<Self> {
        Self::parse_json(json_str)
    }
}

impl TokenizerJson {
    /// Parse `tokenizer.json` from a JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] naming the unknown variant or missing mandatory field if parsing fails.
    pub fn parse_json(json_str: &str) -> Result<Self> {
        let val: serde_json::Value = serde_json::from_str(json_str)
            .map_err(|err| Error::Config(format!("tokenizer.json parse error: {err}")))?;
        Self::from_value(&val)
    }

    /// Parse `tokenizer.json` from a [`serde_json::Value`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] naming the unknown variant or missing mandatory field if parsing fails.
    pub fn from_value(val: &serde_json::Value) -> Result<Self> {
        let mut cloned = val.clone();
        if let Some(model_obj) = cloned
            .get_mut("model")
            .and_then(serde_json::Value::as_object_mut)
            && !model_obj.contains_key("type")
        {
            model_obj.insert(
                "type".to_owned(),
                serde_json::Value::String("BPE".to_owned()),
            );
        }
        serde_json::from_value(cloned)
            .map_err(|err| Error::Config(format!("tokenizer.json parse error: {err}")))
    }

    /// Resolve the effective pre-tokenizer kind.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] if an unlisted pre-tokenizer regex is encountered or if
    /// pre-tokenizer configuration is absent.
    pub fn pre_tokenizer_kind(&self) -> Result<PreTokenizerKind> {
        if let Some(pt) = &self.pre_tokenizer {
            pt.resolve_kind()
        } else {
            if let ModelConfig::Bpe(bpe) = &self.model {
                if bpe.vocab.contains_key("<|begin_of_text|>")
                    || bpe.vocab.contains_key("<|eot_id|>")
                {
                    return Ok(PreTokenizerKind::Llama3);
                }
                if bpe.vocab.contains_key("<|im_start|>") || bpe.vocab.contains_key("<|im_end|>") {
                    return Ok(PreTokenizerKind::Qwen);
                }
                if bpe.merges.is_empty() {
                    return Ok(PreTokenizerKind::Cl100k);
                }
            }
            Err(Error::Config(
                "Missing pre_tokenizer in tokenizer.json: pre-tokenizer configuration is required"
                    .to_owned(),
            ))
        }
    }
}

#[cfg(test)]
mod o200k_tests {
    use flm_common::Result;

    use super::{O200K_BASE_REGEX_PATTERNS, PreTokenizerKind};

    #[test]
    fn test_o200k_base_regex_and_pre_names_resolve_gpt4o() -> Result<()> {
        for &pat in O200K_BASE_REGEX_PATTERNS {
            assert_eq!(PreTokenizerKind::from_regex(pat)?, PreTokenizerKind::Gpt4o);
        }
        for pre in ["gpt-4o", "o200k", "o200k_base", "inkling2"] {
            assert_eq!(
                PreTokenizerKind::from_ggml_pre(pre)?,
                PreTokenizerKind::Gpt4o
            );
        }
        assert!(matches!(
            PreTokenizerKind::from_regex("unregistered-custom-pattern"),
            Err(flm_common::Error::Config(_))
        ));
        Ok(())
    }
}
