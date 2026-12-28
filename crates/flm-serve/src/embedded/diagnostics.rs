#![forbid(unsafe_code)]
//! Context-ledger, BPE pre-tokenizer token counting, connection snippets, and prompt tool extraction (`L114.D`, `L181.A`).

use std::fmt;

use flm_common::{
    ContextCapacity, ContextCapacityUnavailable, ContextLedger, ContextZone, TokenCount,
};
use flm_tokenizer::chat_template::ToolSpec;
use serde::{Deserialize, Serialize};

use super::routes::build_connection_env_snippets;

/// Canonical bounded completion length checked by the decode-degeneracy harness (`L114.D.1`).
pub const BOUNDED_COMPLETION_TOKENS: usize = 64;

/// Action button text when no named API key is configured (`L114.E.2`).
pub const CONNECTION_SNIPPET_CREATE_KEY_ACTION: &str = "[+ Create API Key]";
/// User-facing CLI instruction when an API key must be created first (`L114.E.2`).
pub const CONNECTION_SNIPPET_CLI_INSTRUCTION: &str =
    "Create a Named API Key in Settings > Embedded Server to copy authenticated CLI exports.";

const BPE_SHORT_ASCII_TOKEN_MAX_BYTES: usize = 6;
const BPE_SUBWORD_BYTES_PER_TOKEN: usize = 4;
const BPE_SUBWORD_CEIL_OFFSET: usize = 3;

const TAG_TOOLS_OPEN: &str = "<tools>";
const TAG_TOOLS_CLOSE: &str = "</tools>";
const TAG_THINK_OPEN: &str = "<think>";

const fn style_canonical_slug(style: flm_tokenizer::ChatTemplateStyle) -> &'static str {
    match style {
        flm_tokenizer::ChatTemplateStyle::Bailing => "bailing",
        flm_tokenizer::ChatTemplateStyle::ChatMl => "chatml",
        flm_tokenizer::ChatTemplateStyle::Gemma2 => "gemma2",
        flm_tokenizer::ChatTemplateStyle::Gemma4 => "gemma4",
        flm_tokenizer::ChatTemplateStyle::Glm4 => "glm4",
        flm_tokenizer::ChatTemplateStyle::Phi3 => "phi3",
        flm_tokenizer::ChatTemplateStyle::Phi4 => "phi4",
        flm_tokenizer::ChatTemplateStyle::Kimi => "kimi",
        flm_tokenizer::ChatTemplateStyle::GigaChat4 => "gigachat4",
        flm_tokenizer::ChatTemplateStyle::Inkling2 => "inkling2",
        flm_tokenizer::ChatTemplateStyle::Qwen3Coder => "qwen3_coder",
        flm_tokenizer::ChatTemplateStyle::DeepSeek3 => "deepseek3",
        flm_tokenizer::ChatTemplateStyle::Ministral => "ministral",
        flm_tokenizer::ChatTemplateStyle::Harmony => "harmony",
        flm_tokenizer::ChatTemplateStyle::Granite => "granite",
    }
}

/// Typed error returned when a checkpoint's `model_type` is unknown and no on-disk
/// `chat_template.jinja` is present (`§25.5`, `L114.C.1`, `L114.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnknownChatTemplate {
    /// Offending architecture `model_type` string from `config.json`.
    pub model_type: String,
}

impl UnknownChatTemplate {
    /// Constructs a new [`UnknownChatTemplate`] carrying the unrecognised `model_type`.
    #[must_use]
    pub fn new(model_type: impl Into<String>) -> Self {
        Self {
            model_type: model_type.into(),
        }
    }

    /// Returns the offending `model_type` string slice.
    #[must_use]
    pub fn model_type(&self) -> &str {
        &self.model_type
    }
}

impl fmt::Display for UnknownChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown chat template for checkpoint model_type '")?;
        f.write_str(&self.model_type)?;
        f.write_str("'")
    }
}

impl std::error::Error for UnknownChatTemplate {}

/// Validates an architecture `model_type` against the known deterministic table when no on-disk
/// `chat_template.jinja` overrides it (`§25.5`).
///
/// # Errors
/// Returns [`UnknownChatTemplate`] if `model_type` is not in the explicit architecture table.
pub fn validate_known_chat_template_model_type(
    model_type: &str,
) -> Result<&'static str, UnknownChatTemplate> {
    match flm_tokenizer::ChatTemplateStyle::resolve(
        &flm_tokenizer::CheckpointTemplateSource::from_model_type(model_type),
    ) {
        Ok(style) => return Ok(style_canonical_slug(style)),
        Err(err) => {
            tracing::debug!(
                model_type,
                error = %err,
                "model_type not directly in tokenizer table; checking embedded fallback aliases"
            );
        }
    }
    let normalized = model_type.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "qwen3_8" | "qwen4_exp" | "qwen" | "smollm3" => Ok("chatml"),
        "deepseek_v4" | "deepseek_v41" => Ok("deepseek3"),
        _ => Err(UnknownChatTemplate::new(model_type)),
    }
}

/// Counts tokens for `text` using [`flm_tokenizer::PreTokenizerKind::Qwen`] (`L114.D.1`, `L150.D.1`).
#[must_use]
pub fn count_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let mut total: u32 = 0;
    for piece in flm_tokenizer::PreTokenizerKind::Qwen.pre_tokens(text) {
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            continue;
        }
        let byte_len = trimmed.len();
        let piece_tokens = if trimmed.is_ascii() && byte_len <= BPE_SHORT_ASCII_TOKEN_MAX_BYTES {
            1usize
        } else {
            byte_len
                .saturating_add(BPE_SUBWORD_CEIL_OFFSET)
                .checked_div(BPE_SUBWORD_BYTES_PER_TOKEN)
                .map_or(1, |n| n.max(1))
        };
        let piece_u32 = match u32::try_from(piece_tokens).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        total = total.saturating_add(piece_u32);
    }
    total
}

/// Assembles a tokenizer-measured [`ContextLedger`] for a conversation (`L114.D.1`, `§25.3`).
#[must_use]
pub fn measure_conversation_context_ledger(
    capacity: ContextCapacity,
    system_prompt: &str,
    tool_schemas: &str,
    skill_catalog: &str,
    workspace_and_memories: &str,
    conversation_text: &str,
    attachment_spans: &[TokenCount],
) -> ContextLedger {
    let zone_inputs: &[(ContextZone, &str)] = &[
        (ContextZone::SystemPrompt, system_prompt),
        (ContextZone::ToolSchemas, tool_schemas),
        (ContextZone::SkillCatalog, skill_catalog),
        (ContextZone::WorkspaceAndMemories, workspace_and_memories),
        (ContextZone::Conversation, conversation_text),
    ];
    let measured: Result<ContextLedger, std::convert::Infallible> =
        ContextLedger::measure(capacity, zone_inputs, attachment_spans, |zone_text| {
            Ok(TokenCount::new(count_tokens(zone_text)))
        });
    match measured {
        Ok(ledger) => ledger,
        Err(infallible) => match infallible {},
    }
}

/// Renders the context HUD summary string from a [`ContextLedger`] (`§25.2`, `§25.7`).
#[must_use]
pub fn render_context_hud_label(ledger: &ContextLedger) -> String {
    let used = ledger.used().get();
    match &ledger.capacity {
        ContextCapacity::Known(limit) if limit.get() > 0 => {
            let max_val = limit.get();
            let pct = match u64::from(used)
                .saturating_mul(100)
                .checked_div(u64::from(max_val))
                .as_ref()
            {
                Some(&val) => val,
                None => 0,
            };
            format!("{used} / {max_val} tok ({pct}%)")
        }
        ContextCapacity::Known(_) => {
            let unavailable = ContextCapacityUnavailable::ModelNotAttached;
            format!("{used} / — tok ({unavailable})")
        }
        ContextCapacity::Unavailable { reason } => {
            format!("{used} / — tok ({reason})")
        }
    }
}

/// Honest connection snippet representation (`L114.E.2`, `§25.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConnectionSnippet {
    /// At least one [`crate::NamedApiKey`] is configured; exports are ready to authenticate.
    Ready {
        /// Base URL of the embedded server.
        url: String,
        /// Logical name of the configured API key.
        key_name: String,
    },
    /// Zero [`crate::NamedApiKey`]s are configured; the host must show the key-creation affordance.
    NeedsApiKey {
        /// Actionable button/command label (`"[+ Create API Key]"`).
        create_key_action: String,
    },
}

impl ConnectionSnippet {
    /// Resolves a [`ConnectionSnippet`] from the server `url` and configured [`crate::NamedApiKey`] list.
    #[must_use]
    pub fn from_keys(url: &str, keys: &[crate::NamedApiKey]) -> Self {
        match keys.first() {
            Some(first) => Self::Ready {
                url: url.to_owned(),
                key_name: first.name.clone(),
            },
            None => Self::NeedsApiKey {
                create_key_action: CONNECTION_SNIPPET_CREATE_KEY_ACTION.to_owned(),
            },
        }
    }

    /// Renders shell `export` snippets when [`Self::Ready`] has a matching secret, or an empty vector when [`Self::NeedsApiKey`].
    #[must_use]
    pub fn render_snippets(&self, keys: &[crate::NamedApiKey]) -> Vec<String> {
        let instruction = self.cli_instruction();
        match self {
            Self::Ready { url, .. } => match keys.first() {
                Some(first) => {
                    tracing::debug!(
                        instruction = %instruction,
                        "rendering embedded connection snippets"
                    );
                    build_connection_env_snippets(url, &first.secret)
                }
                None => Vec::new(),
            },
            Self::NeedsApiKey { .. } => {
                tracing::debug!(
                    instruction = %instruction,
                    "skipping embedded connection snippets without configured key"
                );
                Vec::new()
            }
        }
    }

    /// Formats the user-facing CLI/Settings instruction for this [`ConnectionSnippet`].
    #[must_use]
    pub fn cli_instruction(&self) -> String {
        match self {
            Self::Ready { url, key_name } => {
                format!("Ready at {url} (authenticated via key '{key_name}')")
            }
            Self::NeedsApiKey { create_key_action } => {
                format!("{create_key_action} — {CONNECTION_SNIPPET_CLI_INSTRUCTION}")
            }
        }
    }
}

/// Extracts `<tools>...</tools>` JSON schemas and thinking markers from a rendered prompt (`L114.B`).
#[must_use]
pub fn extract_tools_and_thinking_from_prompt(
    prompt: &str,
) -> (
    Vec<flm_agent::tool::ToolSpec>,
    Option<flm_agent::ToolChoice>,
    Option<bool>,
) {
    let mut tools = Vec::new();
    if let Some(start_idx) = prompt.find(TAG_TOOLS_OPEN) {
        let content_start = start_idx + TAG_TOOLS_OPEN.len();
        if let Some(end_rel) = prompt
            .get(content_start..)
            .and_then(|s| s.find(TAG_TOOLS_CLOSE))
        {
            let block = prompt
                .get(content_start..content_start + end_rel)
                .map_or("", str::trim);
            for line in block.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<serde_json::Value>(trimmed) {
                    Ok(val) => {
                        let fn_obj = val.get("function").unwrap_or(&val);
                        if let Some(name) = fn_obj.get("name").and_then(serde_json::Value::as_str) {
                            let description = fn_obj
                                .get("description")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            let parameters = fn_obj
                                .get("parameters")
                                .cloned()
                                .unwrap_or_else(ToolSpec::empty_parameters);
                            tools.push(flm_agent::tool::ToolSpec::new(
                                flm_agent::types::ToolName::new(name.to_owned()),
                                description,
                                parameters,
                            ));
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "skipping non-JSON line inside <tools> block");
                    }
                }
            }
        }
    }

    let tool_choice = (!tools.is_empty()).then_some(flm_agent::ToolChoice::Auto);
    let enable_thinking = if prompt.trim_end().ends_with(TAG_THINK_OPEN)
        || prompt.contains(flm_tokenizer::chat_template::markers::DETAILED_THINKING_ON)
    {
        Some(true)
    } else if prompt.contains(flm_tokenizer::chat_template::markers::DETAILED_THINKING_OFF) {
        Some(false)
    } else {
        None
    };

    (tools, tool_choice, enable_thinking)
}
