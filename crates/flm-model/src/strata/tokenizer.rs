//! Strata split BPE tokenizer loader and Qwen3.8 chat-template formatter (`L189.A`, `L191.C`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use flm_common::{Error, Result};
use flm_tokenizer::{
    AddedTokenEntry, BpeModelConfig, BpeTokenizer, ByteLevelConfig, DecoderConfig, MergeRule,
    ModelConfig, PatternConfig, PreTokenizerConfig, SplitPreTokenizerConfig, Tokenizer,
    TokenizerJson,
};
use serde::{Deserialize, Serialize};

/// GGUF/Strata `token_type` value for normal vocabulary merges (`1`).
const GGUF_TOKEN_TYPE_NORMAL: u8 = 1;
/// GGUF/Strata `token_type` value for control / special tokens (`3`, e.g. `<|im_start|>`, `<|im_end|>`).
const GGUF_TOKEN_TYPE_CONTROL: u8 = 3;
/// GGUF/Strata `token_type` value for user-defined literal tokens (`4`, e.g. `<think>`, `</think>`, `<tool_call>`).
const GGUF_TOKEN_TYPE_USER_DEFINED: u8 = 4;

/// Canonical `ChatML` turn opener (`<|im_start|>`).
pub const CHATML_IM_START: &str = "<|im_start|>";
/// Canonical `ChatML` turn terminator (`<|im_end|>`).
pub const CHATML_IM_END: &str = "<|im_end|>";
/// Canonical end-of-text token (`<|endoftext|>`).
pub const CHATML_ENDOFTEXT: &str = "<|endoftext|>";
/// Canonical reasoning block open tag (`<think>`).
pub const THINK_OPEN_TAG: &str = "<think>";
/// Canonical reasoning block close tag (`</think>`).
pub const THINK_CLOSE_TAG: &str = "</think>";
/// Canonical tool-call block open tag (`<tool_call>`).
pub const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";
/// Canonical tool-call block close tag (`</tool_call>`).
pub const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";

/// Exact `xhigh` system reasoning instruction from `models/edge0-145b/tokenizer/chat_template.jinja` L52.
const REASONING_INSTRUCTIONS_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
/// Exact `low` system reasoning instruction from `models/edge0-145b/tokenizer/chat_template.jinja` L54.
const REASONING_INSTRUCTIONS_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// Canonical `qwen35` / `Cl100k` pre-tokenizer regex (`flm_tokenizer::PreTokenizerKind::Cl100k`).
const CANONICAL_QWEN35_PRE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// `llama.cpp` expanded ASCII-case contraction prefix used in `LLAMA_VOCAB_PRE_TYPE_QWEN35`.
const LLAMA_CPP_CONTRACTIONS_PREFIX: &str =
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])";
/// Equivalent `(?i:...)` contraction prefix accepted by [`flm_tokenizer::PreTokenizerKind`].
const CANONICAL_CONTRACTIONS_PREFIX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";

/// Strata compact `tokenizer/tokenizer.json` manifest pointing to sibling `vocab.json` + `merges.txt` + `token_type.json`.
#[derive(Debug, Clone, Deserialize)]
struct StrataTokenizerManifest {
    model: String,
    #[serde(default)]
    vocab_size: usize,
    #[serde(default)]
    n_merges: usize,
    #[serde(default)]
    special_ids: HashMap<String, u32>,
    #[serde(default)]
    add_bos_token: bool,
    #[serde(default)]
    pre_pattern: String,
}

/// Reasoning effort modes declared in `chat_template.jinja` (`xhigh` default, `medium`, `low`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrataReasoningEffort {
    /// Thorough verification and self-checking (template default).
    #[default]
    XHigh,
    /// Balanced thinking with no extra system effort prompt.
    Medium,
    /// Brief, direct reasoning trace.
    Low,
}

impl StrataReasoningEffort {
    const fn system_instruction(self) -> &'static str {
        match self {
            Self::XHigh => REASONING_INSTRUCTIONS_XHIGH,
            Self::Medium => "",
            Self::Low => REASONING_INSTRUCTIONS_LOW,
        }
    }
}

/// Role of a single turn passed to [`format_strata_chat_prompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrataChatRole {
    /// System prompt (must be the first message when present).
    System,
    /// User message.
    User,
    /// Assistant message (with optional prior reasoning trace).
    Assistant,
    /// Tool execution response (`<tool_response>...</tool_response>`).
    Tool,
}

/// Strongly-typed chat message for [`format_strata_chat_prompt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataChatMessage {
    /// Turn speaker role.
    pub role: StrataChatRole,
    /// Main UTF-8 message text.
    pub content: String,
    /// Optional assistant `<think>...</think>` trace for multi-turn preservation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl StrataChatMessage {
    /// Convenience constructor for a user turn.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: StrataChatRole::User,
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// Convenience constructor for a system turn.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: StrataChatRole::System,
            content: content.into(),
            reasoning_content: None,
        }
    }

    /// Convenience constructor for an assistant turn.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: StrataChatRole::Assistant,
            content: content.into(),
            reasoning_content: None,
        }
    }
}

/// Loaded Strata tokenizer paired with stop/thinking/tool token metadata.
#[derive(Clone)]
pub struct StrataTokenizer {
    inner: Arc<dyn Tokenizer>,
    stop_token_ids: Vec<u32>,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    tool_call_open_id: Option<u32>,
    tool_call_close_id: Option<u32>,
    add_bos_token: bool,
    chat_template_source: Option<String>,
}

impl std::fmt::Debug for StrataTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrataTokenizer")
            .field("vocab_size", &self.inner.vocab_size())
            .field("stop_token_ids", &self.stop_token_ids)
            .field("think_open_id", &self.think_open_id)
            .field("think_close_id", &self.think_close_id)
            .finish_non_exhaustive()
    }
}

impl StrataTokenizer {
    /// Load a tokenizer from in-memory Strata pack tokenizer files (`L191.C`).
    ///
    /// Accepts keys with or without a leading `"tokenizer/"` directory prefix (e.g.,
    /// `"tokenizer/tokenizer.json"` or `"tokenizer.json"`), supporting both Strata's split
    /// `{tokenizer.json, vocab.json, merges.txt, token_type.json}` format and self-contained
    /// Hugging Face `tokenizer.json` files.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if required tokenizer files are absent or invalid.
    pub fn load_from_bytes_map(
        files: &BTreeMap<String, Vec<u8>>,
        skeleton_eos_id: u32,
        skeleton_pad_id: u32,
        expected_vocab_size: usize,
    ) -> Result<Self> {
        let lookup = |bare: &str, prefixed: &str| -> Option<&[u8]> {
            files
                .get(prefixed)
                .or_else(|| files.get(bare))
                .map(Vec::as_slice)
        };
        let tok_bytes = lookup("tokenizer.json", "tokenizer/tokenizer.json").ok_or_else(|| {
            Error::Config("missing tokenizer/tokenizer.json in strata pack".to_owned())
        })?;
        let vocab_opt = lookup("vocab.json", "tokenizer/vocab.json");
        let merges_opt = lookup("merges.txt", "tokenizer/merges.txt");
        let token_type_opt = lookup("token_type.json", "tokenizer/token_type.json");

        let (inner, manifest_eos, manifest_pad, add_bos) =
            if let (Some(vocab_bytes), Some(merges_bytes)) = (vocab_opt, merges_opt) {
                load_split_strata_bpe_bytes(tok_bytes, vocab_bytes, merges_bytes, token_type_opt)?
            } else {
                let json_val: serde_json::Value = serde_json::from_slice(tok_bytes)
                    .map_err(|e| Error::Config(format!("invalid tokenizer.json: {e}")))?;
                let tok = flm_tokenizer::load_tokenizer_from_json(&json_val)?;
                (tok, None, None, false)
            };

        if inner.vocab_size() != expected_vocab_size {
            return Err(Error::Config(format!(
                "tokenizer vocab_size {} != skeleton vocab_size {expected_vocab_size}",
                inner.vocab_size()
            )));
        }

        let single_id = |tok_str: &str| -> Option<u32> {
            match inner.encode(tok_str, true) {
                Ok(ids) if ids.len() == 1 => ids.first().copied(),
                Ok(_) => None,
                Err(err) => {
                    tracing::trace!(token = tok_str, error = %err, "marker token probe failed");
                    None
                }
            }
        };

        let mut stop_token_ids = Vec::new();
        for cand in [
            Some(skeleton_eos_id),
            Some(skeleton_pad_id),
            manifest_eos,
            manifest_pad,
            single_id(CHATML_IM_END),
            single_id(CHATML_ENDOFTEXT),
        ]
        .into_iter()
        .flatten()
        {
            if !stop_token_ids.contains(&cand) {
                stop_token_ids.push(cand);
            }
        }

        let chat_template_source = lookup("chat_template.jinja", "tokenizer/chat_template.jinja")
            .and_then(|raw| match std::str::from_utf8(raw) {
                Ok(s) => Some(s.to_owned()),
                Err(err) => {
                    tracing::debug!(error = %err, "invalid UTF-8 in chat_template.jinja; using canonical ChatML");
                    None
                }
            });

        let think_open_id = single_id(THINK_OPEN_TAG);
        let think_close_id = single_id(THINK_CLOSE_TAG);
        let tool_call_open_id = single_id(TOOL_CALL_OPEN_TAG);
        let tool_call_close_id = single_id(TOOL_CALL_CLOSE_TAG);

        Ok(Self {
            inner,
            stop_token_ids,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
            add_bos_token: add_bos,
            chat_template_source,
        })
    }

    /// Load a tokenizer from a Strata pack's `tokenizer/` directory (`L189.A`).
    ///
    /// Supports both Strata's split `{tokenizer.json, vocab.json, merges.txt, token_type.json}`
    /// format and standard self-contained Hugging Face `tokenizer.json` files.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::Io`] if required tokenizer files are absent or invalid.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_pack_dir(
        pack_dir: &Path,
        skeleton_eos_id: u32,
        skeleton_pad_id: u32,
        expected_vocab_size: usize,
    ) -> Result<Self> {
        let tok_dir = pack_dir.join("tokenizer");
        let tok_json_path = if tok_dir.join("tokenizer.json").is_file() {
            tok_dir.join("tokenizer.json")
        } else if pack_dir.join("tokenizer.json").is_file() {
            pack_dir.join("tokenizer.json")
        } else {
            return Err(Error::Config(format!(
                "missing tokenizer/tokenizer.json in strata pack {}",
                pack_dir.display()
            )));
        };
        let parent_dir = tok_json_path.parent().unwrap_or(pack_dir);
        let mut files = BTreeMap::new();
        files.insert(
            "tokenizer/tokenizer.json".to_owned(),
            std::fs::read(&tok_json_path).map_err(Error::Io)?,
        );
        for name in [
            "vocab.json",
            "merges.txt",
            "token_type.json",
            "chat_template.jinja",
        ] {
            let p = parent_dir.join(name);
            if p.is_file() {
                files.insert(
                    format!("tokenizer/{name}"),
                    std::fs::read(&p).map_err(Error::Io)?,
                );
            }
        }
        Self::load_from_bytes_map(
            &files,
            skeleton_eos_id,
            skeleton_pad_id,
            expected_vocab_size,
        )
    }

    /// Borrow the underlying [`flm_tokenizer::Tokenizer`].
    #[inline]
    #[must_use]
    pub fn inner(&self) -> &Arc<dyn Tokenizer> {
        &self.inner
    }

    /// Encode UTF-8 text (honoring special and added tokens such as `<|im_start|>`, `<think>`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if encoding fails.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if self.add_bos_token {
            tracing::trace!("strata tokenizer encoding with add_bos_token=true");
        }
        self.inner.encode(text, true)
    }

    /// Encode plain UTF-8 text without interpreting special control-token literals.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if encoding fails.
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        self.inner.encode(text, false)
    }

    /// Decode a slice of token IDs into UTF-8 text.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if decoding fails.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.inner.decode(ids, skip_special)
    }

    /// All stop token IDs (`<|im_end|>`, `<|endoftext|>`, GGUF EOS/PAD).
    #[inline]
    #[must_use]
    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_token_ids
    }

    /// Returns `true` if `token_id` terminates generation.
    #[inline]
    #[must_use]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    /// Token ID of `<think>` and `</think>` when present in the vocabulary.
    #[inline]
    #[must_use]
    pub const fn think_token_ids(&self) -> (Option<u32>, Option<u32>) {
        (self.think_open_id, self.think_close_id)
    }

    /// Token ID of `<tool_call>` and `</tool_call>` when present in the vocabulary.
    #[inline]
    #[must_use]
    pub const fn tool_call_token_ids(&self) -> (Option<u32>, Option<u32>) {
        (self.tool_call_open_id, self.tool_call_close_id)
    }

    /// Raw `chat_template.jinja` text if loaded from the pack directory.
    #[inline]
    #[must_use]
    pub fn chat_template_source(&self) -> Option<&str> {
        self.chat_template_source.as_deref()
    }
}

type SplitBpeLoaded = (Arc<dyn Tokenizer>, Option<u32>, Option<u32>, bool);

fn load_split_strata_bpe_bytes(
    manifest_bytes: &[u8],
    vocab_bytes: &[u8],
    merges_bytes: &[u8],
    token_type_bytes: Option<&[u8]>,
) -> Result<SplitBpeLoaded> {
    let manifest: StrataTokenizerManifest = serde_json::from_slice(manifest_bytes)
        .map_err(|e| Error::Config(format!("invalid strata tokenizer/tokenizer.json: {e}")))?;
    if manifest.model != "gpt2" {
        return Err(Error::Config(format!(
            "unsupported strata tokenizer model '{}' (expected 'gpt2')",
            manifest.model
        )));
    }

    let vocab: HashMap<String, u32> = serde_json::from_slice(vocab_bytes)
        .map_err(|e| Error::Config(format!("invalid strata tokenizer/vocab.json: {e}")))?;
    if manifest.vocab_size > 0 && vocab.len() != manifest.vocab_size {
        return Err(Error::Config(format!(
            "tokenizer/vocab.json count {} != manifest vocab_size {}",
            vocab.len(),
            manifest.vocab_size
        )));
    }

    let merges_text = std::str::from_utf8(merges_bytes)
        .map_err(|e| Error::Config(format!("invalid UTF-8 in tokenizer/merges.txt: {e}")))?;
    let mut merges = Vec::with_capacity(manifest.n_merges);
    for line in merges_text.lines() {
        if line.is_empty() || line.starts_with("#version") {
            continue;
        }
        merges.push(MergeRule::String(line.to_owned()));
    }
    if manifest.n_merges > 0 && merges.len() != manifest.n_merges {
        return Err(Error::Config(format!(
            "tokenizer/merges.txt count {} != manifest n_merges {}",
            merges.len(),
            manifest.n_merges
        )));
    }

    let token_types: Vec<u8> = match token_type_bytes {
        Some(tt_bytes) => serde_json::from_slice(tt_bytes)
            .map_err(|e| Error::Config(format!("invalid strata tokenizer/token_type.json: {e}")))?,
        None => vec![GGUF_TOKEN_TYPE_NORMAL; vocab.len()],
    };
    if token_types.len() != vocab.len() {
        return Err(Error::Config(format!(
            "tokenizer/token_type.json len {} != vocab len {}",
            token_types.len(),
            vocab.len()
        )));
    }

    let mut added_tokens = Vec::new();
    for (tok_str, &id) in &vocab {
        let tt = token_types
            .get(id as usize)
            .copied()
            .unwrap_or(GGUF_TOKEN_TYPE_NORMAL);
        if tt == GGUF_TOKEN_TYPE_CONTROL || tt == GGUF_TOKEN_TYPE_USER_DEFINED {
            added_tokens.push(AddedTokenEntry {
                id,
                content: tok_str.clone(),
                single_word: Some(false),
                lstrip: Some(false),
                rstrip: Some(false),
                normalized: Some(false),
                special: Some(tt == GGUF_TOKEN_TYPE_CONTROL),
            });
        }
    }
    added_tokens.sort_by_key(|a| a.id);

    let pattern_str = if manifest.pre_pattern.is_empty() {
        CANONICAL_QWEN35_PRE_PATTERN.to_owned()
    } else {
        manifest
            .pre_pattern
            .replace(LLAMA_CPP_CONTRACTIONS_PREFIX, CANONICAL_CONTRACTIONS_PREFIX)
    };

    let hf_schema = TokenizerJson {
        version: Some("1.0".to_owned()),
        model: ModelConfig::Bpe(BpeModelConfig {
            vocab,
            merges,
            dropout: None,
            unk_token: None,
            continuing_subword_prefix: None,
            end_of_word_suffix: None,
            fuse_unk: None,
            byte_fallback: Some(false),
            ignore_merges: Some(false),
        }),
        added_tokens,
        normalizer: None,
        pre_tokenizer: Some(PreTokenizerConfig::Sequence {
            pretokenizers: vec![
                PreTokenizerConfig::Split(SplitPreTokenizerConfig {
                    pattern: PatternConfig::Regex(pattern_str),
                    behavior: Some("Isolated".to_owned()),
                    invert: Some(false),
                }),
                PreTokenizerConfig::ByteLevel(ByteLevelConfig {
                    add_prefix_space: Some(false),
                    trim_offsets: Some(true),
                    use_regex: Some(false),
                }),
            ],
        }),
        post_processor: None,
        decoder: Some(DecoderConfig::ByteLevel(ByteLevelConfig {
            add_prefix_space: Some(false),
            trim_offsets: Some(true),
            use_regex: Some(false),
        })),
        padding: None,
        truncation: None,
    };

    let serialized = serde_json::to_vec(&hf_schema)
        .map_err(|e| Error::Config(format!("failed serializing BPE tokenizer schema: {e}")))?;
    let bpe = BpeTokenizer::from_json_bytes(&serialized)?;
    let eos = manifest
        .special_ids
        .get("tokenizer.ggml.eos_token_id")
        .copied();
    let pad = manifest
        .special_ids
        .get("tokenizer.ggml.padding_token_id")
        .copied();
    Ok((Arc::new(bpe), eos, pad, manifest.add_bos_token))
}

/// Format a conversation using the exact Qwen3.8 / `qwen4exp` `chat_template.jinja` rules (`L189.A`).
///
/// - When `enable_thinking == false`: appends `<|im_start|>assistant\n<think>\n\n</think>\n\n`
///   and emits no reasoning effort system instruction.
/// - When `enable_thinking == true`: prepends the `effort` system instruction (`xhigh`/`medium`/`low`)
///   and appends `<|im_start|>assistant\n<think>\n`.
///
/// # Errors
/// Returns [`Error::Config`] if `messages` is empty or places a `System` message after index `0`.
pub fn format_strata_chat_prompt(
    messages: &[StrataChatMessage],
    enable_thinking: bool,
    effort: StrataReasoningEffort,
    add_generation_prompt: bool,
) -> Result<String> {
    if messages.is_empty() {
        return Err(Error::Config(
            "format_strata_chat_prompt: messages must not be empty".to_owned(),
        ));
    }
    let reasoning_instr = if enable_thinking {
        effort.system_instruction()
    } else {
        ""
    };

    let mut out = String::new();
    if let Some(first) = messages.first()
        && first.role == StrataChatRole::System
    {
        let sys_content = first.content.trim();
        if !sys_content.is_empty() {
            out.push_str("<|im_start|>system\n");
            if !reasoning_instr.is_empty() {
                out.push_str(reasoning_instr);
                out.push_str("\n\n");
            }
            out.push_str(sys_content);
            out.push_str("<|im_end|>\n");
        } else if !reasoning_instr.is_empty() {
            out.push_str("<|im_start|>system\n");
            out.push_str(reasoning_instr);
            out.push_str("<|im_end|>\n");
        }
    } else if !reasoning_instr.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instr);
        out.push_str("<|im_end|>\n");
    }

    for (idx, msg) in messages.iter().enumerate() {
        let content = msg.content.trim();
        match msg.role {
            StrataChatRole::System => {
                if idx != 0 {
                    return Err(Error::Config(
                        "format_strata_chat_prompt: System message must be at index 0".to_owned(),
                    ));
                }
            }
            StrataChatRole::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            StrataChatRole::Assistant => {
                let reasoning = msg.reasoning_content.as_deref().map_or("", str::trim);
                out.push_str("<|im_start|>assistant\n<think>\n");
                out.push_str(reasoning);
                out.push_str("\n</think>\n\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            StrataChatRole::Tool => {
                let prev_is_tool = idx
                    .checked_sub(1)
                    .and_then(|pi| messages.get(pi))
                    .is_some_and(|m| m.role == StrataChatRole::Tool);
                let next_is_tool = messages
                    .get(idx + 1)
                    .is_some_and(|m| m.role == StrataChatRole::Tool);
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    Ok(out)
}
