#![forbid(unsafe_code)]
//! Corrective observations the loop feeds back to the model instead of silently ending the turn:
//! dialect-aware malformed tool call errors (`L164.B.1`, `L179.B`) and repeated-call nudges (`L164.B.2`).

use flm_tokenizer::chat_template::ToolCallFormat;

use super::{AgentLoop, ids::RunIdScope};
use crate::{
    backend::{ExecutionPath, InferenceBackend},
    hardening::HardenedToolOutput,
    message::Message,
    parser::{MalformedToolCall, ParsedToolCall},
    prompts::raw_templates::malformed_tool_call::ToolCallDialect as TemplateToolCallDialect,
    provenance::Provenance,
    types::ToolName,
};

/// Maximum consecutive steps whose output contains malformed tool calls before the turn ends with
/// [`super::FinishReason::MalformedToolCalls`].
pub const MAX_MALFORMED_TOOL_CALL_RETRIES: usize = 2;

/// Placeholder rendered for a malformed call whose tool name could not be extracted.
const MISSING_TOOL_NAME_PLACEHOLDER: &str = "?";
const TEMPLATE_NAME_MALFORMED_TOOL_CALL: &str = "malformed_tool_call";
const TEMPLATE_NAME_REPEATED_TOOL_CALL: &str = "repeated_tool_call";

const MARKER_BAILING_ARG_KEY: &str = "<arg_key>";
const MARKER_BAILING_ARG_VALUE: &str = "<arg_value>";
const MARKER_QWEN_XML_FN: &str = "<function=";
const MARKER_QWEN_XML_PARAM: &str = "<parameter=";
const MARKER_MINICPM_XML_FN: &str = "<function name=";
const MARKER_MINICPM_XML_PARAM: &str = "<param name=";
const MARKER_GEMMA4_OPEN: &str = "<|tool_call>";
const MARKER_GEMMA4_CLOSE: &str = "<tool_call|>";
const MARKER_DEEPSEEK_PREFIX: &str = "<｜tool▁call";
const MARKER_MINISTRAL_CALLS: &str = "[TOOL_CALLS]";
const MARKER_HARMONY_CHANNEL: &str = "<|channel|>";
const MARKER_HARMONY_FN_TARGET: &str = "to=functions.";
const MARKER_GCML_TOOL_CALLS: &str = "<\u{ff5c}GCML\u{ff5c}tool_calls>";
const MARKER_GCML_INVOKE: &str = "<\u{ff5c}GCML\u{ff5c}invoke";
const MARKER_INKLING2_INVOKE: &str =
    flm_tokenizer::chat_template::dialects::inkling2::INKLING2_CONTENT_INVOKE_TOOL_JSON;
const MARKER_JSON_NAME_KEY: &str = "\"name\"";
const MARKER_JSON_ARGS_KEY: &str = "\"arguments\"";

const FAMILY_BAILING_MARKERS: [&str; 3] = ["bailing", "ling-", "ring-"];
const FAMILY_QWEN_XML_MARKERS: [&str; 6] = [
    "qwen3.5",
    "qwen3_5",
    "qwen3.6",
    "qwen3_6",
    "qwen3-coder",
    "qwen3_coder",
];
const FAMILY_MINICPM_MARKERS: [&str; 1] = ["minicpm"];
const FAMILY_GEMMA_MARKERS: [&str; 1] = ["gemma"];
const FAMILY_DEEPSEEK_MARKERS: [&str; 1] = ["deepseek"];
const FAMILY_MINISTRAL_MARKERS: [&str; 3] = ["ministral", "mistral", "mixtral"];
const FAMILY_HARMONY_MARKERS: [&str; 3] = ["gpt-oss", "gpt_oss", "harmony"];
const FAMILY_GIGACHAT4_MARKERS: [&str; 3] = ["gigachat4", "gigachat-4", "gigachat_4"];
const FAMILY_INKLING2_MARKERS: [&str; 2] = ["inkling2", "inkling-2"];
const FAMILY_REMOTE_NATIVE_MARKERS: [&str; 6] =
    ["gemini", "claude", "gpt-4", "gpt-5", "anthropic", "openai"];

/// Strongly-typed tool-call wire dialect rendered by `malformed_tool_call.tmpl.md` (`L179.B`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum MalformedToolCallDialect {
    /// Standard `ChatML` JSON (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`).
    #[default]
    ChatMlJson,
    /// Bailing V3 XML (`<tool_call>name\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>`).
    BailingXml,
    /// Qwen3-Coder / Qwen3.5 / Qwen3.6 XML (`<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`).
    QwenXml,
    /// `MiniCPM` XML (`<function name="name"><param name="k">v</param></function>`).
    MiniCpmXml,
    /// Gemma 4 (`<|tool_call>call:name{k:v}<tool_call|>`).
    Gemma4,
    /// `DeepSeek` V3 (`<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>`).
    DeepSeek3,
    /// Ministral (`[TOOL_CALLS][{"name": ..., "arguments": {...}}]`).
    Ministral,
    /// Harmony / `gpt-oss` (`<|start|>assistant<|channel|>commentary to=functions.name...<|call|>`).
    Harmony,
    /// `GigaChat` 4 GCML (`<｜GCML｜tool_calls><｜GCML｜invoke name="...">...</｜GCML｜invoke></｜GCML｜tool_calls>`).
    GigaChat4Gcml,
    /// `Inkling-2` JSON (`<|message_model|>{name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`).
    Inkling2Json,
    /// Native provider-structured tool calling (remote function-calling APIs).
    Native,
}

impl From<ToolCallFormat> for MalformedToolCallDialect {
    fn from(format: ToolCallFormat) -> Self {
        match format {
            ToolCallFormat::BailingXml => Self::BailingXml,
            ToolCallFormat::ChatMlJson => Self::ChatMlJson,
            ToolCallFormat::QwenXml => Self::QwenXml,
            ToolCallFormat::MiniCpmXml => Self::MiniCpmXml,
            ToolCallFormat::Gemma4 => Self::Gemma4,
            ToolCallFormat::DeepSeek3 => Self::DeepSeek3,
            ToolCallFormat::Ministral => Self::Ministral,
            ToolCallFormat::Harmony => Self::Harmony,
            ToolCallFormat::GigaChat4Gcml => Self::GigaChat4Gcml,
            ToolCallFormat::Inkling2Json => Self::Inkling2Json,
        }
    }
}

impl MalformedToolCallDialect {
    const fn into_template(self) -> TemplateToolCallDialect {
        match self {
            Self::ChatMlJson => TemplateToolCallDialect::ChatMlJson,
            Self::BailingXml => TemplateToolCallDialect::BailingXml,
            Self::QwenXml => TemplateToolCallDialect::QwenXml,
            Self::MiniCpmXml => TemplateToolCallDialect::MiniCpmXml,
            Self::Gemma4 => TemplateToolCallDialect::Gemma4,
            Self::DeepSeek3 => TemplateToolCallDialect::DeepSeek3,
            Self::Ministral => TemplateToolCallDialect::Ministral,
            Self::Harmony => TemplateToolCallDialect::Harmony,
            Self::GigaChat4Gcml => TemplateToolCallDialect::GigaChat4Gcml,
            Self::Inkling2Json => TemplateToolCallDialect::Inkling2Json,
            Self::Native => TemplateToolCallDialect::Native,
        }
    }

    /// Detects an explicit tool-call dialect from a malformed excerpt when unambiguous markers appear.
    #[must_use]
    pub fn from_excerpt(excerpt: &str) -> Option<Self> {
        if excerpt.contains(MARKER_QWEN_XML_FN) || excerpt.contains(MARKER_QWEN_XML_PARAM) {
            Some(Self::QwenXml)
        } else if excerpt.contains(MARKER_MINICPM_XML_FN)
            || excerpt.contains(MARKER_MINICPM_XML_PARAM)
        {
            Some(Self::MiniCpmXml)
        } else if excerpt.contains(MARKER_BAILING_ARG_KEY)
            || excerpt.contains(MARKER_BAILING_ARG_VALUE)
        {
            Some(Self::BailingXml)
        } else if excerpt.contains(MARKER_GEMMA4_OPEN) || excerpt.contains(MARKER_GEMMA4_CLOSE) {
            Some(Self::Gemma4)
        } else if excerpt.contains(MARKER_DEEPSEEK_PREFIX) {
            Some(Self::DeepSeek3)
        } else if excerpt.contains(MARKER_MINISTRAL_CALLS) {
            Some(Self::Ministral)
        } else if excerpt.contains(MARKER_GCML_TOOL_CALLS) || excerpt.contains(MARKER_GCML_INVOKE) {
            Some(Self::GigaChat4Gcml)
        } else if excerpt.contains(MARKER_INKLING2_INVOKE) {
            Some(Self::Inkling2Json)
        } else if excerpt.contains(MARKER_HARMONY_CHANNEL)
            && excerpt.contains(MARKER_HARMONY_FN_TARGET)
        {
            Some(Self::Harmony)
        } else if excerpt.contains(MARKER_JSON_NAME_KEY) || excerpt.contains(MARKER_JSON_ARGS_KEY) {
            Some(Self::ChatMlJson)
        } else {
            None
        }
    }

    /// Infers the active tool-call dialect from a model identifier and execution path.
    #[must_use]
    pub fn from_model_id(model_id: &str, execution_path: ExecutionPath) -> Option<Self> {
        let lower = model_id.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return None;
        }
        let has_any = |markers: &[&str]| markers.iter().any(|m| lower.contains(m));
        if has_any(&FAMILY_QWEN_XML_MARKERS) {
            Some(Self::QwenXml)
        } else if has_any(&FAMILY_MINICPM_MARKERS) {
            Some(Self::MiniCpmXml)
        } else if has_any(&FAMILY_BAILING_MARKERS) {
            Some(Self::BailingXml)
        } else if has_any(&FAMILY_GIGACHAT4_MARKERS) {
            Some(Self::GigaChat4Gcml)
        } else if has_any(&FAMILY_INKLING2_MARKERS) {
            Some(Self::Inkling2Json)
        } else if has_any(&FAMILY_HARMONY_MARKERS) {
            Some(Self::Harmony)
        } else if has_any(&FAMILY_GEMMA_MARKERS) {
            Some(Self::Gemma4)
        } else if has_any(&FAMILY_DEEPSEEK_MARKERS) {
            Some(Self::DeepSeek3)
        } else if has_any(&FAMILY_MINISTRAL_MARKERS) {
            Some(Self::Ministral)
        } else if execution_path == ExecutionPath::Remote && has_any(&FAMILY_REMOTE_NATIVE_MARKERS)
        {
            Some(Self::Native)
        } else {
            None
        }
    }

    /// Resolves the corrective prompt dialect from model metadata and emitted malformed blocks.
    ///
    /// Model-family dialect takes precedence when known so a QwenXml/BailingXml/MiniCpmXml model
    /// that accidentally hallucinated broken JSON is guided back to its native XML format; when
    /// `model_id` does not name a specific family, unambiguous markers in `malformed` select the
    /// dialect before defaulting to [`Self::ChatMlJson`].
    #[must_use]
    pub fn resolve(
        model_id: &str,
        execution_path: ExecutionPath,
        malformed: &[MalformedToolCall],
    ) -> Self {
        if let Some(by_model) = Self::from_model_id(model_id, execution_path) {
            return by_model;
        }
        for item in malformed {
            if let Some(by_excerpt) = Self::from_excerpt(&item.raw_excerpt) {
                return by_excerpt;
            }
        }
        Self::ChatMlJson
    }
}

/// Error raised when a corrective observation cannot be rendered.
#[derive(Debug, thiserror::Error)]
pub enum ObservationRenderError {
    /// The md-tmpl template failed to render.
    #[error("failed to render corrective observation template '{template}': {source}")]
    Template {
        /// Template name.
        template: &'static str,
        /// Underlying render error.
        #[source]
        source: md_tmpl::TemplateError,
    },
    /// The remaining retry count does not fit the template's integer parameter.
    #[error("malformed tool call retry count does not fit the template integer: {0}")]
    RetryCount(#[from] std::num::TryFromIntError),
}

/// Renders the dialect-aware `<tool_error>` observation text listing every malformed block, the
/// expected call format for `dialect`, and the currently valid tool names (`L164.B.1`, `L179.B`).
///
/// # Errors
/// Returns [`ObservationRenderError`] if `retries_left` overflows `i64` or template rendering fails.
pub fn render_malformed_tool_call_observation(
    malformed: &[MalformedToolCall],
    valid_tools: &[String],
    retries_left: usize,
    dialect: MalformedToolCallDialect,
) -> Result<String, ObservationRenderError> {
    let problems = malformed
        .iter()
        .map(|m| {
            crate::prompts::raw_templates::malformed_tool_call::ParamsProblemsItem::builder()
                .reason(m.reason.as_str())
                .name(m.name.as_deref().unwrap_or(MISSING_TOOL_NAME_PLACEHOLDER))
                .excerpt(m.raw_excerpt.as_str())
                .build()
        })
        .collect::<Vec<_>>();
    let mut sorted_tools = valid_tools.to_vec();
    sorted_tools.sort_unstable();
    crate::prompts::raw_templates::malformed_tool_call::Params::builder()
        .dialect(dialect.into_template())
        .problems(problems)
        .valid_tools(sorted_tools)
        .retries_left(i64::try_from(retries_left)?)
        .build()
        .render()
        .map_err(|source| ObservationRenderError::Template {
            template: TEMPLATE_NAME_MALFORMED_TOOL_CALL,
            source,
        })
}

impl AgentLoop {
    /// Builds the user-role `<tool_error>` observation listing every malformed block, the expected
    /// call shape for `backend`'s active tool dialect, and the valid tool names (`L164.B.1`, `L179.B`).
    pub(super) fn build_malformed_tool_call_observation(
        &self,
        backend: &dyn InferenceBackend,
        ids: &RunIdScope,
        malformed: &[MalformedToolCall],
        retries_left: usize,
    ) -> Result<Message, ObservationRenderError> {
        let valid_tools = self
            .registry
            .tool_specs()
            .into_iter()
            .map(|spec| spec.name.as_str().to_owned())
            .collect::<Vec<_>>();
        let dialect = MalformedToolCallDialect::resolve(
            backend.model_id(),
            backend.caps().execution_path,
            malformed,
        );
        let rendered =
            render_malformed_tool_call_observation(malformed, &valid_tools, retries_left, dialect)?;
        let mut msg = Message::user(rendered);
        msg.id = ids.next_injected_message_id();
        Ok(msg)
    }
}

/// Builds the error tool result returned in place of executing a repeated call (`L164.B.2`, `L164.F.2`).
///
/// # Errors
/// Returns [`ObservationRenderError`] if template rendering fails.
pub fn repeated_tool_call_output(
    call: &ParsedToolCall,
    details: &str,
) -> Result<HardenedToolOutput, ObservationRenderError> {
    let rendered = crate::prompts::raw_templates::repeated_tool_call::Params::builder()
        .tool(call.name.as_str())
        .details(details)
        .build()
        .render()
        .map_err(|source| ObservationRenderError::Template {
            template: TEMPLATE_NAME_REPEATED_TOOL_CALL,
            source,
        })?;
    Ok(HardenedToolOutput {
        id: call.id.clone(),
        name: ToolName::new(&call.name),
        output: rendered,
        is_error: true,
        was_truncated: false,
        truncated_bytes: 0,
        provenance: Provenance::Local,
        was_cancelled: false,
    })
}
