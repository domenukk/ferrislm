//! Bailing V3 Chat template renderer with strongly-typed roles and markers.
use flm_common::Result;
pub use markers::{ChatRole, ParserDialect, ThinkingOption};

pub use crate::{
    chat_template_dialects as dialects, chat_template_markers as markers,
    chat_template_md_tmpl::{self as md_tmpl, *},
    chat_template_message::*,
    chat_template_ollama::{self, *},
    chat_template_source::{self as source, *},
};
use crate::{
    plan::{MediaGrid, MediaKind, MediaRef, MediaSlot, MediaSource, PromptPlan},
    workspace::{EncodeOptions, EncodeScratch},
};

/// Template formatting style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateStyle {
    /// Bailing V3 `<role>ROLE</role>...<|role_end|>` format.
    #[default]
    Bailing,
    /// Qwen / `ChatML` `<|im_start|>role\n...<|im_end|>\n` format.
    ChatMl,
    /// Gemma 2 / Gemma 3 `<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n` format.
    Gemma2,
    /// Gemma 4 `<bos><|turn>role\n...<turn|>\n<|turn>model\n` format.
    Gemma4,
    /// GLM-4 / GLM-5 `[gMASK]<sop><|user|>\n...<|assistant|>\n` format.
    Glm4,
    /// Phi-3 `<|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n` format.
    Phi3,
    /// Phi-4 `<|im_start|>role<|im_sep|>...<|im_end|>` format.
    Phi4,
    /// Kimi `<|im_system|>system<|im_middle|>...<|im_end|><|im_user|>user<|im_middle|>...<|im_end|>` format.
    Kimi,
    /// `GigaChat` 4 `role<|role_sep|>\n...<|message_sep|>\n\n` format with hybrid `<think>` reasoning.
    GigaChat4,
    /// `Inkling-2-Mini` `<|message_user|><|content_text|>...<|end_message|>` / `<|content_model_end_sampling|>` format.
    Inkling2,
    /// Qwen3-Coder XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>` format.
    Qwen3Coder,
    /// `DeepSeek` V3.1/V3.2 `<｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>` format.
    DeepSeek3,
    /// Ministral `[THINK]...[/THINK][TOOL_CALLS]name[ARGS]{...}` format.
    Ministral,
    /// Harmony / gpt-oss `<|start|>...<|channel|>...<|message|>...<|end|>` format.
    Harmony,
    /// IBM Granite 4 / Granite-Docling `<|start_of_role|>ROLE<|end_of_role|>...<|end_of_text|>\n` format.
    Granite,
}

impl ChatTemplateStyle {
    /// Returns the default [`ToolCallFormat`] for this chat template family.
    #[must_use]
    pub const fn default_tool_call_format(self) -> ToolCallFormat {
        match self {
            Self::Bailing => ToolCallFormat::BailingXml,
            Self::ChatMl
            | Self::Gemma2
            | Self::Glm4
            | Self::Phi3
            | Self::Phi4
            | Self::Kimi
            | Self::Granite => ToolCallFormat::ChatMlJson,
            Self::GigaChat4 => ToolCallFormat::GigaChat4Gcml,
            Self::Inkling2 => ToolCallFormat::Inkling2Json,
            Self::Qwen3Coder => ToolCallFormat::QwenXml,
            Self::Gemma4 => ToolCallFormat::Gemma4,
            Self::DeepSeek3 => ToolCallFormat::DeepSeek3,
            Self::Ministral => ToolCallFormat::Ministral,
            Self::Harmony => ToolCallFormat::Harmony,
        }
    }

    /// Returns the paired [`ParserDialect`] for this chat template family (`L106.B.1`).
    #[must_use]
    pub const fn parser_dialect(self) -> ParserDialect {
        self.default_tool_call_format().parser_dialect()
    }

    /// Opening thinking delimiter for this chat template family.
    #[must_use]
    pub const fn thinking_open_delimiter(self) -> &'static str {
        self.parser_dialect().thinking_open_delimiter()
    }

    /// Closing thinking delimiter for this chat template family.
    #[must_use]
    pub const fn thinking_close_delimiter(self) -> &'static str {
        self.parser_dialect().thinking_close_delimiter()
    }

    /// Canonical turn-close special token marker for this chat template style (`L114.C.1`).
    #[must_use]
    pub const fn turn_close_marker(self) -> &'static str {
        match self {
            Self::Bailing => markers::ROLE_BLOCK_END,
            Self::ChatMl | Self::Qwen3Coder | Self::Phi4 | Self::Kimi => markers::CHATML_IM_END,
            Self::Gemma2 => dialects::extended::GEMMA2_TURN_CLOSE,
            Self::Gemma4 => GEMMA4_TURN_END_TOKEN,
            Self::Glm4 => dialects::extended::GLM4_TURN_CLOSE_MARKER,
            Self::GigaChat4 => dialects::extended::GIGACHAT4_MESSAGE_SEP,
            Self::Inkling2 => dialects::inkling2::INKLING2_MODEL_END_SAMPLING,
            Self::Phi3 => PHI3_END_MARKER,
            Self::Harmony => dialects::harmony::HARMONY_RETURN,
            Self::DeepSeek3 => DEEPSEEK_EOS_MARKER,
            Self::Ministral => MINISTRAL_INST_CLOSE,
            Self::Granite => dialects::granite::GRANITE_TURN_CLOSE,
        }
    }

    /// Classify a Jinja template string into a [`ChatTemplateStyle`] by its role markers.
    #[must_use]
    pub fn classify_jinja(jinja: &str) -> Option<Self> {
        dialects::extended::classify_template_markers(jinja)
    }

    pub(crate) fn resolve_with_resolved(
        checkpoint: &CheckpointTemplateSource,
        jinja: Option<&str>,
        resolved_model_type: &mut Option<String>,
    ) -> std::result::Result<Self, UnknownChatTemplate> {
        if let Some(jinja) = jinja {
            if let Some(style) = Self::classify_jinja(jinja) {
                if style == Self::Granite {
                    dialects::granite::check_granite_template_supported(jinja)?;
                }
                return Ok(style);
            }
            return Err(UnknownChatTemplate::malformed(
                "chat_template contains no recognized role markers",
            ));
        }
        if let Some(ref ollama) = checkpoint.chat_template_ollama
            && let Some(style) = Self::classify_jinja(ollama)
        {
            return Ok(style);
        }
        let model_type = if let Some(ref mt) = *resolved_model_type {
            mt.clone()
        } else {
            let mt = checkpoint.try_resolved_model_type()?;
            *resolved_model_type = Some(mt.clone());
            mt
        };
        let normalized = model_type.trim().to_ascii_lowercase();
        for &(known_type, style) in MODEL_TYPE_STYLE_TABLE {
            if normalized == known_type {
                return Ok(style);
            }
        }
        Err(UnknownChatTemplate {
            model_type,
            missing_turn_close_marker: None,
        })
    }

    /// Resolve a [`ChatTemplateStyle`] deterministically from a [`CheckpointTemplateSource`] (`L114.C.1`, `L149.D.2`).
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] when `chat_template.jinja` or `tokenizer_config.json` is malformed
    /// or unrecognized, or when neither `chat_template.jinja` nor `model_type` matches.
    pub fn resolve(
        checkpoint: &CheckpointTemplateSource,
    ) -> std::result::Result<Self, UnknownChatTemplate> {
        let jinja = checkpoint.try_resolved_jinja()?;
        let mut resolved_model_type = None;
        Self::resolve_with_resolved(checkpoint, jinja.as_deref(), &mut resolved_model_type)
    }

    /// Assert that `self.turn_close_marker()` is registered as a single special token in `tokenizer` (`L114.C.1`).
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if `tokenizer` does not recognize the turn-close marker as a single token.
    pub fn validate_turn_close_in_tokenizer(
        self,
        tokenizer: &dyn crate::Tokenizer,
    ) -> std::result::Result<(), UnknownChatTemplate> {
        let marker = self.turn_close_marker();
        if Self::encodes_as_single_non_bos_token(tokenizer, marker) {
            return Ok(());
        }
        if self == Self::Glm4
            && Self::encodes_as_single_non_bos_token(tokenizer, markers::ENDOFTEXT_MARKER)
        {
            return Ok(());
        }
        if self == Self::ChatMl
            && tokenizer.eos_token_id().is_some()
            && (Self::encodes_as_single_non_bos_token(tokenizer, LLAMA_EOS_TURN_CLOSE_MARKER)
                || Self::encodes_as_single_non_bos_token(tokenizer, markers::LLAMA3_EOT_ID))
        {
            return Ok(());
        }
        Err(UnknownChatTemplate {
            model_type: format!("{self:?}"),
            missing_turn_close_marker: Some(marker),
        })
    }

    fn encodes_as_single_non_bos_token(tokenizer: &dyn crate::Tokenizer, marker: &str) -> bool {
        let Ok(ids) = tokenizer.encode(marker, true) else {
            return false;
        };
        let mut slice = ids.as_slice();
        if slice.len() > 1
            && let Some(bos) = tokenizer.bos_token_id()
            && slice.first() == Some(&bos)
        {
            slice = slice.get(1..).unwrap_or(&[]);
        }
        slice.len() == 1
    }
}

const LLAMA_EOS_TURN_CLOSE_MARKER: &str = "</s>";
const GEMMA4_TURN_END_TOKEN: &str = "<turn|>";
const DEEPSEEK_EOS_MARKER: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const MINISTRAL_INST_CLOSE: &str = "[/INST]";
const PHI3_END_MARKER: &str = "<|end|>";

pub(crate) use dialects::MODEL_TYPE_STYLE_TABLE;
pub use dialects::{HarmonyReasoningEffort, ToolCallFormat};

/// Renderer for Bailing V3, `ChatML`, or Gemma 4 chat templates.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    /// Thinking option mode (default: On).
    pub thinking: ThinkingOption,
    /// Tool specifications to render in the system block.
    pub tools: Vec<ToolSpec>,
    /// Template syntax style (default: Bailing).
    pub style: ChatTemplateStyle,
    /// Tool-call serialization and system-footer format (decoupled from turn style).
    pub tool_call_format: ToolCallFormat,
    /// Optional compiled `md-tmpl` template executing checkpoint chat templates (`L143.A.1`).
    pub md_tmpl: Option<MdTmplChatTemplate>,
    /// Whether the underlying checkpoint template supports `<think>` / reasoning blocks (`L165.A.2`).
    pub supports_thinking: bool,
    /// Whether the underlying checkpoint template uses Llama 3 `<|start_header_id|>...<|end_header_id|>` framing.
    pub llama3_headers: bool,
    /// Optional explicit Harmony (`gpt-oss`) reasoning effort (`low` / `medium` / `high`).
    pub reasoning_effort: Option<HarmonyReasoningEffort>,
    /// System message the checkpoint's own template inserts when the conversation has none.
    pub default_system: Option<String>,
}
impl Default for ChatTemplate {
    fn default() -> Self {
        Self::new()
    }
}
impl ChatTemplate {
    fn emit_media_part(&self, plan: &mut PromptPlan, media_ref: &MediaRef, media_kind: MediaKind) {
        let kind = match (media_kind, self.style) {
            (MediaKind::Audio, _) => crate::processor::MediaProcessorKind::WhisperAudio,
            (_, ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder) => {
                crate::processor::MediaProcessorKind::Qwen25Vl
            }
            _ => crate::processor::MediaProcessorKind::Gemma3,
        };
        let lt = crate::processor::FamilyLayoutTokens::default_for(kind);
        let grid = match media_kind {
            MediaKind::Image => MediaGrid::new(1, 16, 16),
            MediaKind::Video => MediaGrid::new(4, 16, 16),
            MediaKind::Audio => MediaGrid::new(1, 1, 128),
        };
        let pad_id = if media_kind == MediaKind::Image {
            lt.image_pad_id
        } else {
            lt.video_pad_id
        };
        let slot = MediaSlot::new(
            media_ref.as_bytes(),
            media_kind,
            grid,
            MediaSource::StoreRef(media_ref.as_bytes()),
        )
        .with_placeholder_id(pad_id);
        let slot_id = plan.add_media_slot(slot);
        if lt.vision_start_id != 0 {
            plan.push_token(lt.vision_start_id);
        }
        plan.push_media_segment(slot_id, media_kind, grid);
        if lt.vision_end_id != 0 {
            plan.push_token(lt.vision_end_id);
        }
    }
    /// Create a new chat template renderer with default settings.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            thinking: ThinkingOption::On,
            tools: Vec::new(),
            style: ChatTemplateStyle::Bailing,
            tool_call_format: ToolCallFormat::BailingXml,
            md_tmpl: None,
            supports_thinking: true,
            llama3_headers: false,
            reasoning_effort: None,
            default_system: None,
        }
    }
    /// Resolve a [`ChatTemplate`] deterministically from [`CheckpointTemplateSource`] (`L114.C.1`, `L149.D.2`, `L165.A.2`).
    ///
    /// Resolves Jinja and `model_type` at most once per checkpoint and avoids compiling an unused
    /// `md-tmpl` translation when no custom `md-tmpl` or Ollama template is present.
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if [`ChatTemplateStyle::resolve`] fails or a template file is malformed.
    pub fn resolve(
        checkpoint: &CheckpointTemplateSource,
    ) -> std::result::Result<Self, UnknownChatTemplate> {
        let has_custom_md_or_ollama = checkpoint.chat_template_ollama.is_some()
            || checkpoint.chat_template_tmpl_md.is_some()
            || checkpoint.chat_template_file.is_some()
            || checkpoint.has_on_disk_custom_template();
        let jinja_res = checkpoint.try_resolved_jinja();
        let md_tmpl = if has_custom_md_or_ollama {
            checkpoint.try_resolved_md_tmpl_with_jinja_result(&jinja_res)?
        } else {
            None
        };
        let mut resolved_model_type: Option<String> = None;
        let style_res = match &jinja_res {
            Ok(jinja_opt) => ChatTemplateStyle::resolve_with_resolved(
                checkpoint,
                jinja_opt.as_deref(),
                &mut resolved_model_type,
            ),
            Err(err) => Err(err.clone()),
        };
        let style = match style_res {
            Ok(s) => s,
            Err(err) => {
                if md_tmpl.is_some() && has_custom_md_or_ollama {
                    ChatTemplateStyle::Bailing
                } else {
                    return Err(err);
                }
            }
        };
        let jinja_opt = match &jinja_res {
            Ok(opt) => opt.as_deref(),
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "ChatTemplate::resolve proceeding with custom md_tmpl after jinja error"
                );
                None
            }
        };
        let need_model_type_for_thinking = style != ChatTemplateStyle::Gemma2
            && jinja_opt.is_none()
            && style != ChatTemplateStyle::Qwen3Coder
            && checkpoint.chat_template_ollama.is_none();
        let need_model_type_for_tools =
            jinja_opt.and_then(ToolCallFormat::classify_jinja).is_none();
        if resolved_model_type.is_none()
            && (need_model_type_for_thinking || need_model_type_for_tools)
        {
            match checkpoint.try_resolved_model_type() {
                Ok(mt) => resolved_model_type = Some(mt),
                Err(err) => {
                    tracing::debug!(?err, "ChatTemplate::resolve: no resolved model_type");
                }
            }
        }
        let model_type_opt = resolved_model_type.as_deref();
        let supports_thinking =
            checkpoint.supports_thinking_with_jinja(style, jinja_opt, model_type_opt);
        let tool_call_format = CheckpointTemplateSource::resolve_tool_call_format_with_jinja(
            style,
            jinja_opt,
            model_type_opt,
        );
        let thinking = if supports_thinking
            && CheckpointTemplateSource::default_thinking_enabled_with_jinja(
                style,
                supports_thinking,
                jinja_opt,
            ) {
            ThinkingOption::On
        } else {
            ThinkingOption::Off
        };
        let mut tpl = Self::new()
            .with_style(style)
            .with_tool_call_format(tool_call_format)
            .with_supports_thinking(supports_thinking)
            .with_thinking(thinking);
        tpl.llama3_headers = checkpoint.uses_llama3_headers_with_jinja(jinja_opt);
        if style == ChatTemplateStyle::Granite {
            tpl.default_system = jinja_opt
                .and_then(dialects::granite::default_system_message)
                .map(str::to_owned);
        }
        if has_custom_md_or_ollama && let Some(md) = md_tmpl {
            tpl = tpl.with_md_tmpl(md.with_style(style).with_tool_call_format(tool_call_format));
        }
        Ok(tpl)
    }
    /// Create a chat template from an Ollama Go-template string (`L143.A.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if translation or compilation fails.
    pub fn from_ollama(go_template: &str) -> Result<Self> {
        let md = MdTmplChatTemplate::compile(&convert_ollama_go_template_to_md_tmpl(go_template)?)?;
        Ok(Self::new().with_md_tmpl(md))
    }
    /// Attach a native [`MdTmplChatTemplate`] to this renderer (`L143.A.1`).
    #[must_use]
    pub fn with_md_tmpl(mut self, template: MdTmplChatTemplate) -> Self {
        self.md_tmpl = Some(template);
        self
    }
    /// Render messages natively via `md-tmpl` (`L143.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if template rendering fails.
    pub fn render_via_md_tmpl(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        add_generation_prompt: bool,
    ) -> Result<String> {
        if let Some(ref md) = self.md_tmpl {
            md.render_with_options(messages, tools, self.thinking, add_generation_prompt)
        } else {
            let md = MdTmplChatTemplate::default_for_style(self.style)?
                .with_tool_call_format(self.tool_call_format);
            md.render_with_options(messages, tools, self.thinking, add_generation_prompt)
        }
    }
    /// Resolve chat template style from a `model_type` string via [`ChatTemplate::resolve`] (`L114.C.1`, `L149.D.2`).
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if `model_type` cannot be resolved to a known chat template.
    pub fn for_model_type(model_type: &str) -> std::result::Result<Self, UnknownChatTemplate> {
        Self::resolve(&CheckpointTemplateSource::from_model_type(model_type))
    }
    /// Resolve chat template style from a model directory via [`ChatTemplate::resolve`] (`L114.C.1`, `L149.D.2`).
    ///
    /// # Errors
    /// Returns [`UnknownChatTemplate`] if the directory's chat template cannot be resolved or is malformed.
    pub fn for_model_dir(
        model_dir: &std::path::Path,
    ) -> std::result::Result<Self, UnknownChatTemplate> {
        Self::resolve(&CheckpointTemplateSource::from_model_dir(model_dir))
    }
    /// Set chat template style.
    #[must_use]
    pub const fn with_style(mut self, style: ChatTemplateStyle) -> Self {
        self.style = style;
        self.tool_call_format = style.default_tool_call_format();
        self
    }
    /// Set the explicit tool-call serialization and system-footer format.
    #[must_use]
    pub const fn with_tool_call_format(mut self, tool_call_format: ToolCallFormat) -> Self {
        self.tool_call_format = tool_call_format;
        self
    }
    /// Set whether this template supports `<think>` / reasoning tags (`L165.A.2`).
    #[must_use]
    pub const fn with_supports_thinking(mut self, supports_thinking: bool) -> Self {
        self.supports_thinking = supports_thinking;
        self
    }
    /// Whether `render(..., add_generation_prompt = true)` appends an open thinking delimiter at
    /// the end of the generation prompt so token 0 starts inside a reasoning block.
    ///
    /// Returns `false` when thinking is unsupported or disabled, and for styles that signal
    /// thinking in the system header or turn format and emit their own opening delimiter on
    /// token 0 (`Gemma4`, `Harmony`, `Inkling2`, `Gemma2`, `Qwen3Coder`, `Phi3`, `Phi4`).
    #[must_use]
    pub const fn prompt_prefills_open_think(&self) -> bool {
        if !self.supports_thinking
            || !matches!(self.thinking, ThinkingOption::On)
            || self.llama3_headers
        {
            return false;
        }
        match self.style {
            ChatTemplateStyle::ChatMl
            | ChatTemplateStyle::Qwen3Coder
            | ChatTemplateStyle::Bailing
            | ChatTemplateStyle::DeepSeek3
            | ChatTemplateStyle::Ministral
            | ChatTemplateStyle::Glm4
            | ChatTemplateStyle::Phi4
            | ChatTemplateStyle::GigaChat4
            | ChatTemplateStyle::Kimi => true,
            ChatTemplateStyle::Gemma4
            | ChatTemplateStyle::Harmony
            | ChatTemplateStyle::Inkling2
            | ChatTemplateStyle::Gemma2
            | ChatTemplateStyle::Phi3
            | ChatTemplateStyle::Granite => false,
        }
    }
    /// Returns the [`ParserDialect`] automatically paired with this template's [`ToolCallFormat`] (`L106.B.1`).
    #[must_use]
    pub const fn parser_dialect(&self) -> ParserDialect {
        self.tool_call_format.parser_dialect()
    }
    /// Set thinking mode.
    #[must_use]
    pub const fn with_thinking(mut self, thinking: ThinkingOption) -> Self {
        self.thinking = thinking;
        self
    }
    /// Set explicit Harmony (`gpt-oss`) reasoning effort (`low`, `medium`, `high`).
    #[must_use]
    pub const fn with_reasoning_effort(mut self, effort: HarmonyReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }
    /// Set tool specifications for system prompt rendering.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }
    /// Render messages into the formatted model prompt string using explicit tool specifications.
    /// # Errors
    /// Returns an error if the formatted chat prompt cannot be constructed.
    pub fn render_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let mut out = String::new();
        self.render_with_tools_into(messages, tools, add_generation_prompt, &mut out)?;
        Ok(out)
    }
    /// Render messages using the provided tool specifications into a caller-owned `String` buffer.
    /// # Errors
    /// Returns an error if the formatted chat prompt cannot be constructed.
    pub fn render_with_tools_into(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        add_generation_prompt: bool,
        out: &mut String,
    ) -> Result<()> {
        if self.md_tmpl.is_some() {
            let rendered = self.render_via_md_tmpl(messages, tools, add_generation_prompt)?;
            out.push_str(&rendered);
            return Ok(());
        }
        if self.llama3_headers {
            return markers::render_llama3_with_tools_into(
                self.tool_call_format,
                messages,
                tools,
                add_generation_prompt,
                out,
            );
        }
        if matches!(
            self.style,
            ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder
        ) {
            return dialects::render_chatml_with_tools_and_format_into(
                self.tool_call_format,
                messages,
                tools,
                self.thinking,
                self.supports_thinking,
                add_generation_prompt,
                out,
            );
        }
        if self.style == ChatTemplateStyle::Gemma4 {
            markers::render_gemma4_with_tools_into(
                messages,
                tools,
                self.thinking,
                add_generation_prompt,
                out,
            );
            return Ok(());
        }
        if self.style == ChatTemplateStyle::DeepSeek3 {
            return dialects::render_deepseek3_with_tools_into(
                messages,
                tools,
                self.thinking,
                add_generation_prompt,
                out,
            );
        }
        if self.style == ChatTemplateStyle::Ministral {
            return dialects::render_ministral_with_tools_into(
                messages,
                tools,
                self.thinking,
                add_generation_prompt,
                out,
            );
        }
        if self.style == ChatTemplateStyle::Harmony {
            let effort = self
                .reasoning_effort
                .unwrap_or_else(|| HarmonyReasoningEffort::from_thinking(self.thinking));
            return dialects::render_harmony_with_tools_and_effort_into(
                messages,
                tools,
                effort,
                add_generation_prompt,
                out,
            );
        }
        if self.style == ChatTemplateStyle::Inkling2 {
            return dialects::inkling2::render_inkling2_with_tools_into(
                messages,
                tools,
                self.thinking,
                out,
            );
        }
        if self.style == ChatTemplateStyle::Granite {
            return dialects::granite::render_granite_with_tools_into(
                messages,
                tools,
                self.default_system.as_deref(),
                add_generation_prompt,
                out,
            );
        }
        if dialects::extended::is_extended_style(self.style) {
            return dialects::extended::render_extended_with_tools_into(
                dialects::extended::ExtendedRenderOptions {
                    style: self.style,
                    tool_call_format: self.tool_call_format,
                    thinking: self.thinking,
                    supports_thinking: self.supports_thinking,
                    add_generation_prompt,
                },
                messages,
                tools,
                out,
            );
        }
        let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
        dialects::render_bailing_system_header(messages.first(), tools, self.thinking, out)?;
        let start_idx = usize::from(first_is_system);
        markers::render_message_body(messages, start_idx, out);
        dialects::render_generation_prompt_with_thinking_cap(
            self.style,
            self.thinking,
            self.supports_thinking,
            add_generation_prompt,
            out,
        );
        Ok(())
    }
    /// Render messages using the configured tool specifications into a prompt string.
    /// # Errors
    /// Returns an error if the formatted chat prompt cannot be constructed.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        self.render_with_tools(messages, &self.tools, add_generation_prompt)
    }
    /// Render messages into a multimodal [`PromptPlan`] using `tokenizer` and scratch buffers
    /// (`docs/design/multimodal_tokenizer.md` §4.4, Track L68.B.4).
    /// Encodes text runs straight into the plan and invokes layout placeholder expansion for
    /// media parts.
    /// # Errors
    /// Returns an error if template rendering, tokenization, or media layout fails.
    pub fn render_into(
        &self,
        messages: &[ChatMessage],
        plan: &mut PromptPlan,
        scratch: &mut EncodeScratch,
    ) -> Result<()> {
        let tok: std::sync::Arc<dyn crate::Tokenizer> = scratch
            .tokenizer
            .clone()
            .unwrap_or_else(|| std::sync::Arc::new(crate::bpe::BpeTokenizer::dummy()));
        self.render_into_with_tokenizer(messages, &self.tools, true, tok.as_ref(), plan, scratch)
    }
    /// Render messages into a multimodal [`PromptPlan`] with an explicit tokenizer, tool specs,
    /// and generation prompt option.
    /// # Errors
    /// Returns an error if template rendering, tokenization, or media layout fails.
    pub fn render_into_with_tokenizer(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        add_generation_prompt: bool,
        tokenizer: &dyn crate::bpe::Tokenizer,
        plan: &mut PromptPlan,
        scratch: &mut EncodeScratch,
    ) -> Result<()> {
        let has_media = messages.iter().any(ChatMessage::has_media);
        if !has_media {
            scratch.text_buf.clear();
            self.render_with_tools_into(
                messages,
                tools,
                add_generation_prompt,
                &mut scratch.text_buf,
            )?;
            dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
            plan.recompute_positions();
            return Ok(());
        }
        if self.style == ChatTemplateStyle::Inkling2 {
            scratch.text_buf.clear();
            dialects::inkling2::render_inkling2_with_tools_into(
                messages,
                tools,
                self.thinking,
                &mut scratch.text_buf,
            )?;
            dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
            plan.recompute_positions();
            return Ok(());
        }
        scratch.text_buf.clear();
        let first_is_system = messages.first().is_some_and(|m| m.role == ChatRole::System);
        self.render_multimodal_system_header_into(
            messages,
            first_is_system,
            tools,
            &mut scratch.text_buf,
        )?;
        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
        let start_idx = usize::from(first_is_system);
        let msgs = messages.get(start_idx..).unwrap_or(&[]);
        let mut in_tool_run = false;
        for (i, msg) in msgs.iter().enumerate() {
            let next_msg = msgs.get(i + 1);
            self.render_multimodal_message_turn_into(
                msg,
                next_msg,
                &mut in_tool_run,
                tokenizer,
                plan,
                scratch,
            )?;
        }
        let skip_gen = self.style == ChatTemplateStyle::GigaChat4
            && messages
                .last()
                .is_some_and(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Thinking));
        dialects::render_generation_prompt_with_thinking_cap(
            self.style,
            self.thinking,
            self.supports_thinking,
            add_generation_prompt && !skip_gen,
            &mut scratch.text_buf,
        );
        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
        plan.recompute_positions();
        Ok(())
    }

    fn render_multimodal_system_header_into(
        &self,
        messages: &[ChatMessage],
        first_is_system: bool,
        tools: &[ToolSpec],
        out: &mut String,
    ) -> Result<()> {
        if matches!(
            self.style,
            ChatTemplateStyle::ChatMl | ChatTemplateStyle::Qwen3Coder
        ) {
            dialects::render_chatml_header_with_format_into(
                self.tool_call_format,
                messages.first(),
                tools,
                out,
            )?;
        } else if self.style == ChatTemplateStyle::Gemma4 {
            let sys_slice = if first_is_system {
                messages.get(..1).unwrap_or(&[])
            } else {
                &[]
            };
            markers::render_gemma4_with_tools_into(sys_slice, tools, self.thinking, false, out);
        } else if self.style == ChatTemplateStyle::DeepSeek3 {
            dialects::render_deepseek3_header_into(messages.first(), tools, out)?;
        } else if self.style == ChatTemplateStyle::Ministral {
            dialects::render_ministral_header_into(messages.first(), tools, out)?;
        } else if self.style == ChatTemplateStyle::Harmony {
            let effort = self
                .reasoning_effort
                .unwrap_or_else(|| HarmonyReasoningEffort::from_thinking(self.thinking));
            dialects::render_harmony_header_with_effort_into(messages.first(), tools, effort, out)?;
        } else if self.style == ChatTemplateStyle::Granite {
            dialects::granite::render_granite_header_into(
                messages.first().filter(|m| m.role == ChatRole::System),
                tools,
                self.default_system.as_deref(),
                out,
            )?;
        } else if dialects::extended::is_extended_style(self.style) {
            dialects::extended::render_extended_system_only_header_into(
                self.style,
                self.tool_call_format,
                messages.first().filter(|m| m.role == ChatRole::System),
                tools,
                out,
            )?;
        } else {
            dialects::render_bailing_system_header(messages.first(), tools, self.thinking, out)?;
        }
        Ok(())
    }

    fn render_multimodal_message_turn_into(
        &self,
        msg: &ChatMessage,
        next_msg: Option<&ChatMessage>,
        in_tool_run: &mut bool,
        tokenizer: &dyn crate::bpe::Tokenizer,
        plan: &mut PromptPlan,
        scratch: &mut EncodeScratch,
    ) -> Result<()> {
        dialects::push_multimodal_msg_prefix(
            self.style,
            msg.role,
            in_tool_run,
            &mut scratch.text_buf,
        );
        let mut already_emitted_body = false;
        if msg.role == ChatRole::Assistant
            && self.style == ChatTemplateStyle::GigaChat4
            && self.supports_thinking
        {
            already_emitted_body = dialects::gigachat4::push_gigachat4_multimodal_think_prefix(
                self.thinking,
                msg,
                &mut scratch.text_buf,
            );
        } else if msg.role == ChatRole::Assistant
            && self.style != ChatTemplateStyle::Gemma4
            && self.supports_thinking
        {
            if let Some(ref r) = msg.reasoning_content {
                let clean_r = markers::sanitize_role_delimiters(ChatRole::Thinking, r.trim());
                scratch.text_buf.push_str(markers::THINK_START);
                scratch.text_buf.push_str(&clean_r);
                scratch.text_buf.push_str(markers::THINK_END);
            } else if !msg.has_media() && msg.text_cow().contains(markers::THINK_END) {
                let text = msg.text_cow();
                let (think, body) = markers::extract_thinking(&text);
                let clean_think = md_tmpl_core::sanitize_tokens_str(think.trim());
                scratch.text_buf.push_str(markers::THINK_START);
                scratch.text_buf.push_str(&clean_think);
                scratch.text_buf.push_str(markers::THINK_END);
                let body_clean =
                    markers::sanitize_role_delimiters(msg.role, body.trim_start_matches('\n'));
                scratch
                    .text_buf
                    .push_str(&markers::escape_stray_think_tags(&body_clean));
                already_emitted_body = true;
            } else {
                scratch.text_buf.push_str(markers::THINK_EMPTY);
            }
        }
        if !already_emitted_body {
            for part in &msg.content {
                match part {
                    ContentPart::Text(t) => {
                        let clean = markers::sanitize_role_delimiters(msg.role, t);
                        if msg.role == ChatRole::Assistant && msg.reasoning_content.is_some() {
                            scratch
                                .text_buf
                                .push_str(&markers::escape_stray_think_tags(&clean));
                        } else {
                            scratch.text_buf.push_str(&clean);
                        }
                    }
                    ContentPart::Image(media_ref) => {
                        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
                        self.emit_media_part(plan, media_ref, MediaKind::Image);
                    }
                    ContentPart::Video(media_ref) => {
                        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
                        self.emit_media_part(plan, media_ref, MediaKind::Video);
                    }
                    ContentPart::Audio(media_ref) => {
                        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)?;
                        self.emit_media_part(plan, media_ref, MediaKind::Audio);
                    }
                }
            }
        }
        if self.style == ChatTemplateStyle::Granite && msg.role == ChatRole::Assistant {
            let has_text = !msg.text_cow().is_empty();
            dialects::granite::push_granite_tool_calls(msg, has_text, &mut scratch.text_buf)?;
        }
        dialects::push_multimodal_msg_suffix(
            self.style,
            msg.role,
            next_msg.is_some_and(|next| next.role == ChatRole::Tool),
            in_tool_run,
            &mut scratch.text_buf,
        );
        dialects::flush_text_buf_into_plan(tokenizer, scratch, plan)
    }
    /// Format a branch's post-fork `<ensemble_role_directive>` suffix (`Rule CoW-Role-Suffix`, `L112.A.2`).
    ///
    /// Keeps `[0..T_shared]` 100% identical across all $K$ branches by injecting the branch's
    /// role directive immediately before `<role>ASSISTANT</role>` after `SessionState::fork_cow()`.
    #[must_use]
    pub fn format_ensemble_role_directive_suffix(
        &self,
        agent_role: &str,
        system_prompt_override: Option<&str>,
    ) -> String {
        let mut suffix = String::new();
        suffix.push_str(ENSEMBLE_ROLE_DIRECTIVE_OPEN);
        suffix.push_str("role: ");
        suffix.push_str(agent_role.trim());
        if let Some(directive) = system_prompt_override {
            let trimmed = directive.trim();
            if !trimmed.is_empty() {
                suffix.push_str("\ndirective: ");
                suffix.push_str(trimmed);
            }
        }
        suffix.push_str(ENSEMBLE_ROLE_DIRECTIVE_CLOSE);
        dialects::render_generation_prompt_with_thinking_cap(
            self.style,
            self.thinking,
            self.supports_thinking,
            true,
            &mut suffix,
        );
        suffix
    }
    /// Render the shared prefix `[0..T_shared]` once and tokenize per-branch `<ensemble_role_directive>`
    /// suffixes `$\Delta_k$` (`Rule CoW-Role-Suffix`, `L112.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if template rendering or tokenization fails.
    pub fn render_ensemble_shared_prefix_and_suffixes(
        &self,
        messages: &[ChatMessage],
        branch_overrides: &[(&str, Option<&str>)],
        tokenizer: &dyn crate::bpe::Tokenizer,
    ) -> Result<EnsembleRoleSuffixPlan> {
        let shared_prefix_prompt = self.render(messages, false)?;
        let shared_prefix_tokens =
            tokenizer.encode_with_options(&shared_prefix_prompt, EncodeOptions::DEFAULT)?;
        let mut branch_suffix_prompts = Vec::with_capacity(branch_overrides.len());
        let mut branch_suffix_tokens = Vec::with_capacity(branch_overrides.len());
        for &(agent_role, sys_override) in branch_overrides {
            let suffix_prompt =
                self.format_ensemble_role_directive_suffix(agent_role, sys_override);
            let suffix_toks = tokenizer
                .encode_with_options(&suffix_prompt, EncodeOptions::TEMPLATE_CONTINUATION)?;
            branch_suffix_prompts.push(suffix_prompt);
            branch_suffix_tokens.push(suffix_toks);
        }
        Ok(EnsembleRoleSuffixPlan {
            shared_prefix_prompt,
            shared_prefix_tokens,
            branch_suffix_prompts,
            branch_suffix_tokens,
        })
    }
}
pub use dialects::{
    ENSEMBLE_ROLE_DIRECTIVE_CLOSE, ENSEMBLE_ROLE_DIRECTIVE_OPEN, EnsembleRoleSuffixPlan,
};

#[cfg(test)]
mod tests {
    use super::{ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource, ThinkingOption};

    #[test]
    fn gemma4_supports_opt_in_thinking_and_prompt_prefill_classification() {
        for mt in ["gemma4", "gemma4_text", "gemma4_unified"] {
            let tpl = ChatTemplate::for_model_type(mt).expect("gemma4 resolves");
            assert_eq!(tpl.style, ChatTemplateStyle::Gemma4);
            assert!(tpl.supports_thinking);
            assert_eq!(tpl.thinking, ThinkingOption::Off);
            assert!(!tpl.prompt_prefills_open_think());
            let on = tpl.with_thinking(ThinkingOption::On);
            assert!(!on.prompt_prefills_open_think());
        }
        let g4_src = CheckpointTemplateSource::from_model_type("gemma4").with_chat_template_jinja(
            "{%- if enable_thinking is defined and enable_thinking -%}<|think|>\n{%- endif -%}<|turn>model\n<|channel>thought\n<channel|><turn|>",
        );
        let g4 = ChatTemplate::resolve(&g4_src).expect("gemma4 jinja resolves");
        assert!(g4.supports_thinking && g4.thinking == ThinkingOption::Off);
        let opt_out_src = CheckpointTemplateSource::from_model_type("qwen3_5")
            .with_chat_template_jinja(
                "<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}<|im_end|>",
            );
        let opt_out = ChatTemplate::resolve(&opt_out_src).expect("opt-out jinja resolves");
        assert!(opt_out.supports_thinking && opt_out.thinking == ThinkingOption::On);

        for style in [
            ChatTemplateStyle::ChatMl,
            ChatTemplateStyle::Qwen3Coder,
            ChatTemplateStyle::Bailing,
            ChatTemplateStyle::DeepSeek3,
            ChatTemplateStyle::Ministral,
            ChatTemplateStyle::Glm4,
            ChatTemplateStyle::Phi4,
            ChatTemplateStyle::GigaChat4,
            ChatTemplateStyle::Kimi,
        ] {
            let on = ChatTemplate::new()
                .with_style(style)
                .with_supports_thinking(true)
                .with_thinking(ThinkingOption::On);
            assert!(on.prompt_prefills_open_think());
            let off = on.clone().with_thinking(ThinkingOption::Off);
            assert!(!off.prompt_prefills_open_think());
            let no_sup = on.with_supports_thinking(false);
            assert!(!no_sup.prompt_prefills_open_think());
        }
        for style in [
            ChatTemplateStyle::Gemma4,
            ChatTemplateStyle::Harmony,
            ChatTemplateStyle::Inkling2,
            ChatTemplateStyle::Gemma2,
            ChatTemplateStyle::Phi3,
            ChatTemplateStyle::Granite,
        ] {
            let on = ChatTemplate::new()
                .with_style(style)
                .with_supports_thinking(true)
                .with_thinking(ThinkingOption::On);
            assert!(!on.prompt_prefills_open_think());
        }
    }
}
