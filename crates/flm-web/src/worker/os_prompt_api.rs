//! Browser Built-In Prompt API (`globalThis.ai.languageModel` / `os/web-prompt-api`)
//! `js_sys::Reflect` capability probe and streaming completion bridge (`L166.B.1`).
//!
//! When running inside a Chromium/browser environment that exposes `globalThis.ai.languageModel`,
//! this module probes `ai.languageModel.capabilities()`, creates a session via
//! `ai.languageModel.create({ systemPrompt, temperature })`, and streams tokens from
//! `session.promptStreaming(prompt)`. When `globalThis.ai.languageModel` is absent, it returns an
//! honest [`WebPromptApiAvailability::Unavailable`] / [`WebError::Capability`] without fabricating output.

use std::sync::atomic::AtomicBool;
#[cfg(target_arch = "wasm32")]
use std::sync::atomic::Ordering;

use flm_agent::{ContentPart, Message, Role};
use serde::{Deserialize, Serialize};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, JsValue};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

use crate::error::{Result, WebError};

/// Canonical catalogue identifier for the Browser Built-In Prompt API model (`L166.B.1`).
pub const WEB_PROMPT_API_MODEL_ID: &str = "os/web-prompt-api";

/// Canonical system model slug for `globalThis.ai.languageModel`.
pub const WEB_PROMPT_API_SYSTEM_SLUG: &str = "web.window-ai.language-model";

/// Default context window reported when `capabilities()` does not specify `maxTokens`.
pub const DEFAULT_WEB_PROMPT_API_CONTEXT_TOKENS: u32 = 4096;

#[cfg(target_arch = "wasm32")]
const MIN_PROMPT_API_TEMPERATURE: f32 = 0.0;
#[cfg(target_arch = "wasm32")]
const MAX_PROMPT_API_TEMPERATURE: f32 = 2.0;

/// Returns `true` if `model_id` refers to the browser `globalThis.ai.languageModel` runtime.
#[must_use]
pub fn is_web_prompt_api_model_id(model_id: &str) -> bool {
    matches!(
        model_id.trim(),
        WEB_PROMPT_API_MODEL_ID
            | WEB_PROMPT_API_SYSTEM_SLUG
            | "window.ai.languageModel"
            | "os/system-default"
    )
}

/// Availability verdict for `globalThis.ai.languageModel` (`os/web-prompt-api`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WebPromptApiAvailability {
    /// `globalThis.ai.languageModel` is present and ready for inference.
    Available {
        /// Underlying system model slug.
        model_id: String,
        /// Maximum context window in tokens.
        max_context_tokens: u32,
        /// Whether `promptStreaming` is supported.
        supports_streaming: bool,
    },
    /// `globalThis.ai.languageModel` is absent, disabled, or still downloading assets.
    Unavailable {
        /// Machine-readable reason (`"requires_browser_window_ai"`, `"model_assets_not_downloaded"`, `"hardware_not_eligible"`).
        reason: String,
        /// Diagnostic detail message.
        detail: String,
    },
}

impl WebPromptApiAvailability {
    /// Returns `true` if `globalThis.ai.languageModel` is ready to serve inference.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

/// Formats a slice of [`Message`]s into `(system_prompt, user_prompt)` for `ai.languageModel`.
#[must_use]
pub fn extract_prompt_api_messages(messages: &[Message]) -> (Option<String>, String) {
    let mut sys_parts = Vec::new();
    let mut turns = Vec::new();
    for msg in messages {
        let mut text_parts = Vec::with_capacity(msg.content.len());
        for part in &msg.content {
            match part {
                ContentPart::Text(text) => text_parts.push(text.clone()),
                ContentPart::ToolCall {
                    name, arguments, ..
                } => text_parts.push(format!(
                    "<tool_call>{{\"name\":\"{name}\",\"arguments\":{arguments}}}</tool_call>"
                )),
                ContentPart::ToolResult { output, .. } => text_parts.push(output.clone()),
                ContentPart::Reasoning(_) => {}
            }
        }
        let combined = text_parts.join("\n");
        if combined.trim().is_empty() {
            continue;
        }
        match msg.role {
            Role::System => sys_parts.push(combined),
            Role::User => turns.push(format!("User: {combined}")),
            Role::Assistant => turns.push(format!("Assistant: {combined}")),
            Role::Tool => turns.push(format!("Tool Result: {combined}")),
        }
    }
    let system_prompt = if sys_parts.is_empty() {
        None
    } else {
        Some(sys_parts.join("\n\n"))
    };
    (system_prompt, turns.join("\n\n"))
}

#[cfg(target_arch = "wasm32")]
fn resolve_ai_language_model_namespace() -> std::result::Result<JsValue, (String, String)> {
    let global = js_sys::global();
    let ai_val = js_sys::Reflect::get(&global, &JsValue::from_str("ai")).map_err(|err| {
        (
            "requires_browser_window_ai".to_owned(),
            format!("Reflect::get(globalThis, 'ai') failed: {err:?}"),
        )
    })?;
    if !ai_val.is_undefined() && !ai_val.is_null() {
        let lm_val =
            js_sys::Reflect::get(&ai_val, &JsValue::from_str("languageModel")).map_err(|err| {
                (
                    "requires_browser_window_ai".to_owned(),
                    format!("Reflect::get(globalThis.ai, 'languageModel') failed: {err:?}"),
                )
            })?;
        if !lm_val.is_undefined() && !lm_val.is_null() {
            return Ok(lm_val);
        }
    }
    let top_lm =
        js_sys::Reflect::get(&global, &JsValue::from_str("LanguageModel")).map_err(|err| {
            (
                "requires_browser_window_ai".to_owned(),
                format!("Reflect::get(globalThis, 'LanguageModel') failed: {err:?}"),
            )
        })?;
    if !top_lm.is_undefined() && !top_lm.is_null() {
        return Ok(top_lm);
    }
    Err((
        "requires_browser_window_ai".to_owned(),
        "globalThis.ai.languageModel is not present in this browser runtime".to_owned(),
    ))
}

#[cfg(target_arch = "wasm32")]
fn reflect_str_prop(target: &JsValue, key: &str) -> Option<String> {
    match js_sys::Reflect::get(target, &JsValue::from_str(key)) {
        Ok(val) => val.as_string(),
        Err(err) => {
            tracing::trace!("Reflect::get('{key}') returned error: {err:?}");
            None
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn reflect_u32_prop(target: &JsValue, key: &str) -> Option<u32> {
    match js_sys::Reflect::get(target, &JsValue::from_str(key)) {
        Ok(val) => {
            let num = val.as_f64()?;
            if num > 0.0 && num <= f64::from(u32::MAX) {
                match format!("{num:.0}").parse::<u32>() {
                    Ok(parsed) => Some(parsed),
                    Err(err) => {
                        tracing::trace!("Failed parsing u32 property '{key}': {err}");
                        None
                    }
                }
            } else {
                None
            }
        }
        Err(err) => {
            tracing::trace!("Reflect::get('{key}') returned error: {err:?}");
            None
        }
    }
}

/// Probes `globalThis.ai.languageModel.capabilities()` via `js_sys::Reflect` (`L166.B.1`).
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsValue and JsFuture are !Send on single-threaded wasm32"
    )
)]
pub async fn probe_web_prompt_api_availability() -> WebPromptApiAvailability {
    #[cfg(target_arch = "wasm32")]
    {
        let lm = match resolve_ai_language_model_namespace() {
            Ok(v) => v,
            Err((reason, detail)) => {
                return WebPromptApiAvailability::Unavailable { reason, detail };
            }
        };
        let cap_fn_val = match js_sys::Reflect::get(&lm, &JsValue::from_str("capabilities")) {
            Ok(v) if v.is_function() => v,
            _ => match js_sys::Reflect::get(&lm, &JsValue::from_str("availability")) {
                Ok(v) if v.is_function() => v,
                _ => {
                    return WebPromptApiAvailability::Unavailable {
                        reason: "requires_browser_window_ai".to_owned(),
                        detail: "globalThis.ai.languageModel does not expose capabilities() or availability()".to_owned(),
                    };
                }
            },
        };
        let Ok(cap_fn) = cap_fn_val.dyn_into::<js_sys::Function>() else {
            return WebPromptApiAvailability::Unavailable {
                reason: "requires_browser_window_ai".to_owned(),
                detail: "capabilities property is not callable".to_owned(),
            };
        };
        let promise_val = match cap_fn.call0(&lm) {
            Ok(v) => v,
            Err(err) => {
                return WebPromptApiAvailability::Unavailable {
                    reason: "requires_browser_window_ai".to_owned(),
                    detail: format!("ai.languageModel.capabilities() threw: {err:?}"),
                };
            }
        };
        let Ok(promise) = promise_val.dyn_into::<js_sys::Promise>() else {
            return WebPromptApiAvailability::Unavailable {
                reason: "requires_browser_window_ai".to_owned(),
                detail: "ai.languageModel.capabilities() did not return a Promise".to_owned(),
            };
        };
        let caps = match JsFuture::from(promise).await {
            Ok(v) => v,
            Err(err) => {
                return WebPromptApiAvailability::Unavailable {
                    reason: "requires_browser_window_ai".to_owned(),
                    detail: format!("ai.languageModel.capabilities() rejected: {err:?}"),
                };
            }
        };
        let status_str = caps
            .as_string()
            .or_else(|| reflect_str_prop(&caps, "available"))
            .unwrap_or_else(|| "no".to_owned());
        match status_str.trim().to_ascii_lowercase().as_str() {
            "readily" | "available" => {
                let max_tokens = reflect_u32_prop(&caps, "maxTokens")
                    .unwrap_or(DEFAULT_WEB_PROMPT_API_CONTEXT_TOKENS);
                WebPromptApiAvailability::Available {
                    model_id: WEB_PROMPT_API_SYSTEM_SLUG.to_owned(),
                    max_context_tokens: max_tokens,
                    supports_streaming: true,
                }
            }
            "after-download" | "downloading" | "downloadable" => {
                WebPromptApiAvailability::Unavailable {
                    reason: "model_assets_not_downloaded".to_owned(),
                    detail: format!(
                        "Browser Prompt API model requires download (status='{status_str}')"
                    ),
                }
            }
            other => WebPromptApiAvailability::Unavailable {
                reason: "hardware_not_eligible".to_owned(),
                detail: format!("Browser Prompt API reported available='{other}'"),
            },
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        WebPromptApiAvailability::Unavailable {
            reason: "requires_browser_window_ai".to_owned(),
            detail:
                "globalThis.ai.languageModel (os/web-prompt-api) requires a browser WASM runtime"
                    .to_owned(),
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn reflect_optional_function(target: &JsValue, key: &str) -> Option<js_sys::Function> {
    match js_sys::Reflect::get(target, &JsValue::from_str(key)) {
        Ok(v) => match v.dyn_into::<js_sys::Function>() {
            Ok(f) => Some(f),
            Err(non_fn) => {
                tracing::trace!("{key} is not a Function: {non_fn:?}");
                None
            }
        },
        Err(err) => {
            tracing::trace!("Reflect::get('{key}') error: {err:?}");
            None
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn build_prompt_api_session_options(
    system_prompt: Option<&str>,
    temperature: f32,
) -> js_sys::Object {
    let opts = js_sys::Object::new();
    if let Some(sys) = system_prompt
        && let Err(err) = js_sys::Reflect::set(
            &opts,
            &JsValue::from_str("systemPrompt"),
            &JsValue::from_str(sys),
        )
    {
        tracing::debug!("Failed setting systemPrompt on ai.languageModel options: {err:?}");
    }
    if let Err(err) = js_sys::Reflect::set(
        &opts,
        &JsValue::from_str("temperature"),
        &JsValue::from_f64(f64::from(
            temperature.clamp(MIN_PROMPT_API_TEMPERATURE, MAX_PROMPT_API_TEMPERATURE),
        )),
    ) {
        tracing::debug!("Failed setting temperature on ai.languageModel options: {err:?}");
    }
    opts
}

/// Executes a streaming generation turn via `globalThis.ai.languageModel.create()` and
/// `session.promptStreaming()` (`L166.B.1`).
///
/// # Errors
/// Returns [`WebError::Capability`] if `globalThis.ai.languageModel` is absent or unavailable,
/// or [`WebError::Engine`] if the session or stream rejects.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsValue and JsFuture are !Send on single-threaded wasm32"
    )
)]
pub async fn stream_web_prompt_api_completion<F>(
    messages: &[Message],
    temperature: f32,
    _max_tokens: Option<u32>,
    abort_flag: &AtomicBool,
    on_delta: F,
) -> Result<String>
where
    F: FnMut(String),
{
    let (system_prompt, user_prompt) = extract_prompt_api_messages(messages);
    if user_prompt.trim().is_empty() {
        return Err(WebError::Worker(
            "os/web-prompt-api user_prompt must not be empty".to_owned(),
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        tracing::trace!(
            temperature,
            has_system_prompt = system_prompt.is_some(),
            aborted = abort_flag.load(std::sync::atomic::Ordering::Relaxed),
            "os/web-prompt-api stream_web_prompt_api_completion invoked on non-wasm32 host"
        );
        drop(on_delta);
        Err(WebError::Capability(
            "os/web-prompt-api unavailable (requires_browser_window_ai): globalThis.ai.languageModel is not available outside a browser WASM runtime".to_owned(),
        ))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut on_delta = on_delta;
        let lm = resolve_ai_language_model_namespace().map_err(|(reason, detail)| {
            WebError::Capability(format!(
                "os/web-prompt-api unavailable ({reason}): {detail}"
            ))
        })?;
        let create_val =
            js_sys::Reflect::get(&lm, &JsValue::from_str("create")).map_err(|err| {
                WebError::Capability(format!(
                    "Reflect::get(ai.languageModel, 'create') failed: {err:?}"
                ))
            })?;
        let create_fn = create_val
            .dyn_into::<js_sys::Function>()
            .map_err(|bad_val| {
                WebError::Capability(format!(
                    "globalThis.ai.languageModel.create is not a function: {bad_val:?}"
                ))
            })?;

        let opts = build_prompt_api_session_options(system_prompt.as_deref(), temperature);
        let session_promise = create_fn
            .call1(&lm, &opts)
            .map_err(|err| WebError::Engine(format!("ai.languageModel.create() threw: {err:?}")))?
            .dyn_into::<js_sys::Promise>()
            .map_err(|bad_val| {
                WebError::Engine(format!(
                    "ai.languageModel.create() did not return a Promise: {bad_val:?}"
                ))
            })?;
        let session = JsFuture::from(session_promise).await.map_err(|err| {
            WebError::Engine(format!("ai.languageModel.create() rejected: {err:?}"))
        })?;

        let prompt_arg = JsValue::from_str(&user_prompt);
        if let Some(stream_fn) = reflect_optional_function(&session, "promptStreaming") {
            let stream_obj = stream_fn.call1(&session, &prompt_arg).map_err(|err| {
                WebError::Engine(format!("session.promptStreaming() threw: {err:?}"))
            })?;
            if let Some(get_reader_fn) = reflect_optional_function(&stream_obj, "getReader") {
                let reader = get_reader_fn.call0(&stream_obj).map_err(|err| {
                    WebError::Engine(format!("stream.getReader() threw: {err:?}"))
                })?;
                let read_fn = js_sys::Reflect::get(&reader, &JsValue::from_str("read"))
                    .map_err(|err| {
                        WebError::Engine(format!("Reflect::get(reader, 'read') failed: {err:?}"))
                    })?
                    .dyn_into::<js_sys::Function>()
                    .map_err(|bad_val| {
                        WebError::Engine(format!("reader.read is not a function: {bad_val:?}"))
                    })?;

                let mut accumulated = String::new();
                loop {
                    if abort_flag.load(Ordering::Acquire) {
                        if let Some(cancel_fn) = reflect_optional_function(&reader, "cancel")
                            && let Err(err) = cancel_fn.call0(&reader)
                        {
                            tracing::debug!("reader.cancel() error: {err:?}");
                        }
                        break;
                    }
                    let step_promise = read_fn
                        .call0(&reader)
                        .map_err(|err| WebError::Engine(format!("reader.read() threw: {err:?}")))?
                        .dyn_into::<js_sys::Promise>()
                        .map_err(|bad_val| {
                            WebError::Engine(format!(
                                "reader.read() did not return a Promise: {bad_val:?}"
                            ))
                        })?;
                    let step_obj = JsFuture::from(step_promise).await.map_err(|err| {
                        WebError::Engine(format!("reader.read() rejected: {err:?}"))
                    })?;
                    let done = match js_sys::Reflect::get(&step_obj, &JsValue::from_str("done")) {
                        Ok(v) => v.as_bool() == Some(true),
                        Err(err) => {
                            tracing::trace!("Reflect::get(step, 'done') error: {err:?}");
                            false
                        }
                    };
                    if done {
                        break;
                    }
                    if let Some(chunk_str) = reflect_str_prop(&step_obj, "value")
                        && !chunk_str.is_empty()
                    {
                        let delta =
                            if !accumulated.is_empty() && chunk_str.starts_with(&accumulated) {
                                let suffix = chunk_str[accumulated.len()..].to_owned();
                                accumulated = chunk_str;
                                suffix
                            } else {
                                accumulated.push_str(&chunk_str);
                                chunk_str
                            };
                        if !delta.is_empty() {
                            on_delta(delta);
                        }
                    }
                }
                return Ok(accumulated);
            }
        }

        let prompt_val =
            js_sys::Reflect::get(&session, &JsValue::from_str("prompt")).map_err(|err| {
                WebError::Engine(format!("Reflect::get(session, 'prompt') failed: {err:?}"))
            })?;
        let prompt_fn = prompt_val
            .dyn_into::<js_sys::Function>()
            .map_err(|bad_val| {
                WebError::Engine(format!("session.prompt is not a function: {bad_val:?}"))
            })?;
        let resp_promise = prompt_fn
            .call1(&session, &prompt_arg)
            .map_err(|err| WebError::Engine(format!("session.prompt() threw: {err:?}")))?
            .dyn_into::<js_sys::Promise>()
            .map_err(|bad_val| {
                WebError::Engine(format!(
                    "session.prompt() did not return a Promise: {bad_val:?}"
                ))
            })?;
        let resp_val = JsFuture::from(resp_promise)
            .await
            .map_err(|err| WebError::Engine(format!("session.prompt() rejected: {err:?}")))?;
        let full_text = resp_val.as_string().unwrap_or_else(String::new);
        if !full_text.is_empty() {
            on_delta(full_text.clone());
        }
        Ok(full_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_web_prompt_api_probe_and_honest_unavailable_on_non_browser_host() {
        assert!(is_web_prompt_api_model_id("os/web-prompt-api"));
        assert!(is_web_prompt_api_model_id("web.window-ai.language-model"));
        assert!(!is_web_prompt_api_model_id("qwen3-4b"));

        let avail = probe_web_prompt_api_availability().await;
        assert!(!avail.is_available());
        match avail {
            WebPromptApiAvailability::Unavailable { reason, detail } => {
                assert_eq!(reason, "requires_browser_window_ai");
                assert!(detail.contains("globalThis.ai.languageModel"));
            }
            WebPromptApiAvailability::Available { .. } => {
                panic!("expected Unavailable outside browser window.ai runtime");
            }
        }

        let messages = vec![
            Message::new(Role::System, "Be concise."),
            Message::user("Hello web prompt API"),
        ];
        let (sys, usr) = extract_prompt_api_messages(&messages);
        assert_eq!(sys.as_deref(), Some("Be concise."));
        assert_eq!(usr, "User: Hello web prompt API");

        let abort = AtomicBool::new(false);
        let mut emitted = Vec::new();
        let err = stream_web_prompt_api_completion(&messages, 0.2, Some(64), &abort, |d| {
            emitted.push(d);
        })
        .await
        .expect_err("stream_web_prompt_api_completion must return Err outside browser");
        assert!(err.to_string().contains("os/web-prompt-api unavailable"));
        assert_eq!(emitted.len(), 0);
    }
}
