//! Request-scoped `Arc<[ToolSpec]>` staging and rendered prompt diagnostic capture (`L83.B.3`, `L114.B.1`, `L180.F`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{Message, ToolSpec, backend::ToolChoice, to_tokenizer_tool_specs};
use flm_common::Error as CoreError;
use flm_engine::Engine;
use flm_tokenizer::{ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource, ThinkingOption};

use super::chat_conv::{convert_agent_messages_to_chat_with_format, trim_trailing_empty_assistant};
use crate::prefix_cache::{AdapterIdentity, ConfigFingerprint};

/// Strongly typed key for request tool declarations computed independently of [`ConfigFingerprint`] (`L153.A.4`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct StagedToolsKey(pub u64);

impl StagedToolsKey {
    /// Compute a distinct key from tools, tool choice, and adapter identity.
    #[must_use]
    pub fn compute(
        tools: &[ToolSpec],
        tool_choice: Option<&ToolChoice>,
        adapter: AdapterIdentity,
    ) -> Self {
        let mut hash = crate::config::FNV_OFFSET_BASIS_64;
        for &b in adapter.digest().raw() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(crate::config::FNV_PRIME_64);
        }
        for spec in tools {
            for &b in spec.name.as_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(crate::config::FNV_PRIME_64);
            }
            for &b in spec.parameters.to_string().as_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(crate::config::FNV_PRIME_64);
            }
        }
        if let Some(choice) = tool_choice {
            let tag: u8 = match choice {
                ToolChoice::Auto => 1,
                ToolChoice::None => 2,
                ToolChoice::Required => 3,
                ToolChoice::Named(_) => 4,
            };
            hash ^= u64::from(tag);
            hash = hash.wrapping_mul(crate::config::FNV_PRIME_64);
        }
        let raw = if hash == 0 { 1 } else { hash };
        Self(raw)
    }
}

/// Request-scoped immutable tool declarations (`Arc<[ToolSpec]>`) paired with `ToolChoice` and `AdapterIdentity` (`L180.F`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedRequestTools {
    /// Deterministic key over `(tools, tool_choice, adapter)`.
    pub key: StagedToolsKey,
    /// Shared immutable `Arc<[ToolSpec]>` slice scoped strictly to the owning request (`0` global map growth).
    pub tools: Arc<[ToolSpec]>,
    /// Optional per-request tool-choice policy.
    pub tool_choice: Option<ToolChoice>,
    /// Active adapter identity under which the request executes.
    pub adapter: AdapterIdentity,
}

impl ScopedRequestTools {
    /// Construct request-scoped tool declarations from `tools`, `tool_choice`, and `adapter`.
    #[must_use]
    pub fn from_request(
        tools: &[ToolSpec],
        tool_choice: Option<&ToolChoice>,
        adapter: AdapterIdentity,
    ) -> Self {
        let key = StagedToolsKey::compute(tools, tool_choice, adapter);
        let shared_tools: Arc<[ToolSpec]> = if tools.is_empty() {
            Arc::from([])
        } else {
            Arc::from(tools.to_vec().into_boxed_slice())
        };
        Self {
            key,
            tools: shared_tools,
            tool_choice: tool_choice.cloned(),
            adapter,
        }
    }
}

/// Maximum number of concurrently staged [`StagedToolsKey`] entries (`L180.F`).
///
/// Request-scoped callers pass `GenerateRequest::tools` or `GenerateRequest::scoped_tools`
/// directly and retain zero cache entries.
pub const MAX_STAGED_REQUEST_TOOL_ENTRIES: usize = 64;

type SharedToolSpecs = Arc<[ToolSpec]>;

#[derive(Debug, Default)]
struct BoundedStagedToolsCache {
    entries: std::collections::HashMap<
        StagedToolsKey,
        (SharedToolSpecs, Option<ToolChoice>, AdapterIdentity),
    >,
    order: std::collections::VecDeque<StagedToolsKey>,
}

impl BoundedStagedToolsCache {
    fn insert(
        &mut self,
        key: StagedToolsKey,
        tools: SharedToolSpecs,
        choice: Option<ToolChoice>,
        adapter: AdapterIdentity,
    ) {
        if self.entries.contains_key(&key) {
            self.order.retain(|&existing| existing != key);
        } else {
            while self.entries.len() >= MAX_STAGED_REQUEST_TOOL_ENTRIES {
                let Some(evicted) = self.order.pop_front() else {
                    break;
                };
                self.entries.remove(&evicted);
            }
        }
        self.entries.insert(key, (tools, choice, adapter));
        self.order.push_back(key);
    }

    fn get(&self, key: StagedToolsKey) -> Option<(SharedToolSpecs, Option<ToolChoice>)> {
        self.entries
            .get(&key)
            .map(|(tools, choice, _adapter)| (Arc::clone(tools), choice.clone()))
    }

    fn remove(&mut self, key: StagedToolsKey) -> bool {
        let removed = self.entries.remove(&key).is_some();
        if removed {
            self.order.retain(|&existing| existing != key);
        }
        removed
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

static BOUNDED_STAGED_TOOLS: std::sync::LazyLock<std::sync::Mutex<BoundedStagedToolsCache>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(BoundedStagedToolsCache::default()));

/// Compute the KV-affecting [`ConfigFingerprint`] for `adapter` without staging global tool specs (`L180.F`).
#[must_use]
pub fn compute_request_config_fingerprint(adapter: AdapterIdentity) -> ConfigFingerprint {
    let mut hash = crate::config::FNV_OFFSET_BASIS_64;
    for &b in adapter.digest().raw() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(crate::config::FNV_PRIME_64);
    }
    let raw = if hash == 0 { 1 } else { hash };
    ConfigFingerprint::with_adapter_digest(raw, adapter.digest())
}

/// Compute the KV-affecting [`ConfigFingerprint`] for a request without retaining unbounded global state (`L83.B.3`, `L180.F`).
#[must_use]
pub fn stage_request_tools_and_compute_fingerprint(
    _tools: &[ToolSpec],
    _tool_choice: Option<&ToolChoice>,
    adapter: AdapterIdentity,
) -> ConfigFingerprint {
    compute_request_config_fingerprint(adapter)
}

/// Stage request tools as a shared `Arc<[ToolSpec]>` inside a strictly bounded (`<= 64`) LRU ring
/// and return `(ConfigFingerprint, StagedToolsKey)` (`L153.A.4`, `L180.F`).
#[must_use]
pub fn stage_request_tools_with_key(
    tools: &[ToolSpec],
    tool_choice: Option<&ToolChoice>,
    adapter: AdapterIdentity,
) -> (ConfigFingerprint, StagedToolsKey) {
    let staged_key = StagedToolsKey::compute(tools, tool_choice, adapter);
    if !tools.is_empty() || tool_choice.is_some() {
        let shared_tools: SharedToolSpecs = Arc::from(tools);
        let mut cache = BOUNDED_STAGED_TOOLS.lock().unwrap_or_else(|poison| {
            tracing::warn!(
                error = %poison,
                "BOUNDED_STAGED_TOOLS mutex poisoned in stage_request_tools_with_key; recovering"
            );
            poison.into_inner()
        });
        cache.insert(staged_key, shared_tools, tool_choice.cloned(), adapter);
    }
    (compute_request_config_fingerprint(adapter), staged_key)
}

/// Explicitly release a [`StagedToolsKey`] entry once a request completes (`L180.F`).
pub fn release_staged_request_tools(key: StagedToolsKey) -> bool {
    BOUNDED_STAGED_TOOLS
        .lock()
        .unwrap_or_else(|poison| {
            tracing::warn!(
                error = %poison,
                "BOUNDED_STAGED_TOOLS mutex poisoned in release_staged_request_tools; recovering"
            );
            poison.into_inner()
        })
        .remove(key)
}

/// Current number of entries held in the bounded staged-tools cache (`<= MAX_STAGED_REQUEST_TOOL_ENTRIES`, `L180.F`).
#[must_use]
pub fn staged_request_tools_len() -> usize {
    BOUNDED_STAGED_TOOLS
        .lock()
        .unwrap_or_else(|poison| {
            tracing::warn!(
                error = %poison,
                "BOUNDED_STAGED_TOOLS mutex poisoned in staged_request_tools_len; recovering"
            );
            poison.into_inner()
        })
        .len()
}

/// Build request-scoped `(ConfigFingerprint, ScopedRequestTools)` (`0` global `HashMap` retention, `L180.F`).
#[must_use]
pub fn build_scoped_request_tools(
    tools: &[ToolSpec],
    tool_choice: Option<&ToolChoice>,
    adapter: AdapterIdentity,
) -> (ConfigFingerprint, ScopedRequestTools) {
    let fp = compute_request_config_fingerprint(adapter);
    let scoped = ScopedRequestTools::from_request(tools, tool_choice, adapter);
    (fp, scoped)
}

pub(crate) fn peek_staged_tools(
    key: Option<StagedToolsKey>,
) -> (Option<SharedToolSpecs>, Option<ToolChoice>) {
    let Some(key) = key else {
        return (None, None);
    };
    let entry = BOUNDED_STAGED_TOOLS
        .lock()
        .unwrap_or_else(|poison| {
            tracing::warn!(
                error = %poison,
                "BOUNDED_STAGED_TOOLS mutex poisoned in peek_staged_tools; recovering"
            );
            poison.into_inner()
        })
        .get(key);
    match entry {
        Some((tools, choice)) => (Some(tools), choice),
        None => (None, None),
    }
}

const PROMPT_PREVIEW_BOUND_BYTES: usize = 256;

/// Snapshot of the most recently rendered prompt captured by `render_prompt_once` (`L114.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RenderedPromptDiagnostic {
    /// Resolved chat template style identifier.
    pub chat_template_style: String,
    /// Checkpoint `model_type` string.
    pub model_type: String,
    /// Total byte length of the rendered prompt.
    pub rendered_byte_len: usize,
    /// Up to the leading 256 UTF-8-safe bytes of the rendered prompt.
    pub leading_preview: String,
    /// Up to the trailing 256 UTF-8-safe bytes of the rendered prompt.
    pub trailing_preview: String,
}

static LAST_RENDERED_PROMPT_DIAGNOSTIC: std::sync::Mutex<Option<RenderedPromptDiagnostic>> =
    std::sync::Mutex::new(None);

/// Read the most recently captured [`RenderedPromptDiagnostic`] (`L114.B.1`).
#[must_use]
pub fn last_rendered_prompt_diagnostic() -> Option<RenderedPromptDiagnostic> {
    match LAST_RENDERED_PROMPT_DIAGNOSTIC.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

pub(crate) fn record_rendered_prompt_diagnostic(
    style: ChatTemplateStyle,
    model_type: &str,
    rendered: &str,
) {
    let rendered_byte_len = rendered.len();
    let leading_end =
        rendered.floor_char_boundary(PROMPT_PREVIEW_BOUND_BYTES.min(rendered_byte_len));
    let trailing_start =
        rendered.ceil_char_boundary(rendered_byte_len.saturating_sub(PROMPT_PREVIEW_BOUND_BYTES));
    let leading_preview = rendered
        .get(..leading_end)
        .map_or_else(String::new, str::to_owned);
    let trailing_preview = rendered
        .get(trailing_start..)
        .map_or_else(String::new, str::to_owned);
    let style_str = format!("{style:?}");
    let _span = tracing::debug_span!(
        "flm_rendered_prompt",
        chat_template_style = %style_str,
        model_type = model_type,
        rendered_byte_len = rendered_byte_len,
        leading_256 = %leading_preview,
        trailing_256 = %trailing_preview,
    )
    .entered();
    tracing::debug!(
        chat_template_style = %style_str,
        model_type = model_type,
        rendered_byte_len = rendered_byte_len,
        leading_256 = %leading_preview,
        trailing_256 = %trailing_preview,
        "Captured rendered prompt diagnostic (L114.B.1)"
    );
    let diag = RenderedPromptDiagnostic {
        chat_template_style: style_str,
        model_type: model_type.to_owned(),
        rendered_byte_len,
        leading_preview,
        trailing_preview,
    };
    match LAST_RENDERED_PROMPT_DIAGNOSTIC.lock() {
        Ok(mut guard) => {
            *guard = Some(diag);
        }
        Err(poisoned) => {
            *poisoned.into_inner() = Some(diag);
        }
    }
}

/// Formats agent messages and tools into a model prompt (`L114.C.1`).
///
/// # Errors
/// Returns [`CoreError`] if chat template resolution or rendering fails.
pub fn format_messages_to_prompt_with_tools(
    model_type: &str,
    messages: &[Message],
    tools: &[ToolSpec],
    tool_choice: Option<&ToolChoice>,
    enable_thinking: bool,
) -> Result<String, CoreError> {
    let trimmed = trim_trailing_empty_assistant(messages);
    let thinking = if enable_thinking {
        ThinkingOption::On
    } else {
        ThinkingOption::Off
    };
    let effective_tools = if matches!(tool_choice, Some(ToolChoice::None)) {
        Vec::new()
    } else {
        to_tokenizer_tool_specs(tools)
    };
    let template = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_type(model_type))?
        .with_thinking(thinking)
        .with_tools(effective_tools);
    let chat_messages =
        convert_agent_messages_to_chat_with_format(trimmed, template.tool_call_format);
    let (prefix_messages, trailing_assistant_prefix) = match chat_messages.split_last() {
        Some((last, rest))
            if last.role == flm_tokenizer::ChatRole::Assistant && !rest.is_empty() =>
        {
            (rest, Some(last.text_cow()))
        }
        _ => (chat_messages.as_slice(), None),
    };
    let mut rendered = template.render(prefix_messages, true)?;
    if let Some(ref partial_asst) = trailing_assistant_prefix {
        rendered.push_str(partial_asst.as_ref());
    }
    record_rendered_prompt_diagnostic(template.style, model_type, &rendered);
    Ok(rendered)
}

/// Render chat `messages` into a model prompt without tool declarations.
///
/// # Errors
/// Returns an [`CoreError`] if chat template rendering fails.
pub fn format_messages_to_prompt(
    model_type: &str,
    messages: &[Message],
    enable_thinking: bool,
) -> Result<String, CoreError> {
    format_messages_to_prompt_with_tools(model_type, messages, &[], None, enable_thinking)
}

/// Tokens of an empty prompt: the only request shape that reaches tokenization here, because
/// token, text and message prompts are rendered by `render_prompt_once` first.
pub(crate) fn resolve_prompt_tokens(engine: &Engine) -> Result<Vec<u32>, String> {
    engine
        .tokenizer
        .encode("", true)
        .map_err(|e| format!("Tokenizer encode error: {e}"))
}
