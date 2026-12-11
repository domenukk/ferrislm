//! Streaming generation handle, native OS bridge payload builder, and catalogue listing row builder
//! for [`super::OsSystemInferenceBackend`].

use std::sync::{Arc, Mutex};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    Message, Role, TokenCount,
    backend::{GenerationHandle, NextEventFuture, TokenEvent},
};
#[cfg(not(target_arch = "wasm32"))]
use flm_config::OS_SYSTEM_MODEL_SIZE_TAG;
use flm_config::OsSystemModelEntryConfig;
#[cfg(not(target_arch = "wasm32"))]
use flm_get::ModelModalityCapabilities;
use serde::Serialize;

#[cfg(not(target_arch = "wasm32"))]
use super::ModelRuntimeDescriptor;
use super::{
    OsPromptRequestId, OsSystemChatRequest, OsSystemRuntimeStatus, OsSystemStreamEvent,
    PendingOsStreamingState, SharedOsSystemRuntimeRegistry,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::{catalogue::ModelEntry, models::CatalogueListing};

const DEFAULT_OS_MAX_TOKENS: u32 = 512;

#[derive(Debug, Serialize)]
struct OsNativeBridgePayload<'a> {
    request_id: &'a str,
    prompt_id: &'a str,
    preset: &'static str,
    system_model_slug: &'static str,
    system_instructions: &'a Option<String>,
    user_prompt: &'a str,
    max_tokens: u32,
    temperature: f32,
    response_json_schema: &'a Option<String>,
    stream: bool,
}

#[derive(Debug)]
struct OsStreamingGenerationHandle {
    request_id: OsPromptRequestId,
    state: Arc<Mutex<PendingOsStreamingState>>,
    registry: Arc<SharedOsSystemRuntimeRegistry>,
}

impl GenerationHandle for OsStreamingGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let state_arc = Arc::clone(&self.state);
        let req_id = self.request_id.clone();
        let registry = Arc::clone(&self.registry);
        Box::pin(async move {
            loop {
                let notify = {
                    let mut state = match state_arc.lock() {
                        Ok(g) => g,
                        Err(err) => {
                            tracing::warn!(error = %err, "PendingOsStreamingState lock poisoned in next_event");
                            registry.remove_pending_request(&req_id);
                            return None;
                        }
                    };
                    if state.aborted {
                        registry.remove_pending_request(&req_id);
                        return None;
                    }
                    if let Some(evt) = state.events.pop_front() {
                        if matches!(evt, TokenEvent::Error(_)) {
                            state.error = None;
                        }
                        if matches!(evt, TokenEvent::Finish | TokenEvent::Error(_)) {
                            registry.remove_pending_request(&req_id);
                        }
                        return Some(evt);
                    }
                    if state.finished {
                        if let Some(err) = state.error.take() {
                            registry.remove_pending_request(&req_id);
                            return Some(TokenEvent::Error(err));
                        }
                        registry.remove_pending_request(&req_id);
                        return None;
                    }
                    Arc::clone(&state.notify)
                };
                notify.notified().await;
            }
        })
    }

    fn abort(&mut self) {
        match self.state.lock() {
            Ok(mut state) => {
                state.aborted = true;
                state.finished = true;
                state.events.clear();
                state.notify.notify_one();
            }
            Err(err) => {
                tracing::warn!(error = %err, "PendingOsStreamingState lock poisoned in abort");
            }
        }
        self.registry.remove_pending_request(&self.request_id);
    }
}

impl Drop for OsStreamingGenerationHandle {
    fn drop(&mut self) {
        self.registry.remove_pending_request(&self.request_id);
    }
}

/// First-class [`InferenceBackend`] executing turns on an OS NPU/ANE system model
/// (`Apple FoundationModels` on iOS/macOS, `Google AICore / Gemini Nano` on Android, `window.ai` on Web).
#[derive(Debug, Clone)]
pub struct OsSystemInferenceBackend {
    entry: OsSystemModelEntryConfig,
    resolved_id: String,
    registry: Arc<SharedOsSystemRuntimeRegistry>,
    caps: BackendCaps,
}

impl OsSystemInferenceBackend {
    /// Creates a new [`OsSystemInferenceBackend`] for `entry` backed by `registry`.
    #[must_use]
    pub fn new(
        entry: OsSystemModelEntryConfig,
        registry: Arc<SharedOsSystemRuntimeRegistry>,
    ) -> Self {
        let ctx = entry.resolved_context_window();
        let resolved_id = entry.resolved_id();
        let caps = BackendCaps {
            supports_reasoning: false,
            supports_tools: entry.resolved_supports_tools(),
            max_context_length: TokenCount::new(ctx),
            execution_path: ExecutionPath::CpuReference,
        };
        Self {
            entry,
            resolved_id,
            registry,
            caps,
        }
    }

    /// Formats a [`GenerateRequest`] (`messages` + `tools`) into an [`OsSystemChatRequest`].
    #[must_use]
    pub fn build_chat_request(&self, req: &GenerateRequest) -> OsSystemChatRequest {
        let mut sys_parts = Vec::new();
        let mut turns = Vec::new();

        for msg in &req.messages {
            let text = render_message_text(msg);
            if text.trim().is_empty() {
                continue;
            }
            match msg.role {
                Role::System => sys_parts.push(text),
                Role::User => turns.push(format!("User: {text}")),
                Role::Assistant => turns.push(format!("Assistant: {text}")),
                Role::Tool => turns.push(format!("Tool Result: {text}")),
            }
        }

        if !req.tools.is_empty() && self.entry.resolved_supports_tools() {
            let mut tool_guide = String::from(
                "Available Tools (emit `<tool_call>{\"name\":\"<tool>\",\"arguments\":{...}}</tool_call>` to invoke):\n",
            );
            for tool in &req.tools {
                tool_guide.push_str("- ");
                tool_guide.push_str(&tool.name);
                tool_guide.push_str(": ");
                tool_guide.push_str(&tool.description);
                tool_guide.push('\n');
            }
            sys_parts.push(tool_guide);
        }

        let budget_chars = usize::try_from(self.entry.resolved_context_window())
            .unwrap_or(4_096)
            .saturating_mul(2);
        let sys_cap = budget_chars.div_euclid(3);
        let prompt_cap = budget_chars.saturating_sub(sys_cap).max(512);

        if turns.is_empty()
            && let Some(fallback) = sys_parts.pop()
        {
            turns.push(fallback);
        }

        let mut user_prompt = turns.join("\n\n");
        if user_prompt.len() > prompt_cap {
            let start = user_prompt.floor_char_boundary(user_prompt.len() - prompt_cap);
            user_prompt = user_prompt.split_off(start);
        }

        let system_instructions = if sys_parts.is_empty() {
            None
        } else {
            let mut joined = sys_parts.join("\n\n");
            if joined.len() > sys_cap {
                let end = joined.floor_char_boundary(sys_cap);
                joined.truncate(end);
            }
            Some(joined)
        };

        OsSystemChatRequest {
            request_id: OsPromptRequestId::next_monotonic(self.entry.preset),
            preset: self.entry.preset,
            system_instructions,
            user_prompt,
            max_tokens: req.max_tokens.map_or(DEFAULT_OS_MAX_TOKENS, |t| t.0),
            temperature: req.temperature,
            response_json_schema: req.grammar_schema.clone(),
        }
    }

    /// Builds the wire JSON dictionary passed to `HostDeviceBridgePlugin.{swift,kt}` (`os_local_model_stream` / `os_local_model_generate`)
    /// or `window.ai.languageModel.promptStreaming`.
    #[must_use]
    pub fn build_native_bridge_payload(chat_req: &OsSystemChatRequest) -> serde_json::Value {
        let payload = OsNativeBridgePayload {
            request_id: chat_req.request_id.as_str(),
            prompt_id: chat_req.request_id.as_str(),
            preset: chat_req.preset.canonical_catalogue_id(),
            system_model_slug: chat_req.preset.system_model_slug(),
            system_instructions: &chat_req.system_instructions,
            user_prompt: &chat_req.user_prompt,
            max_tokens: chat_req.max_tokens,
            temperature: chat_req.temperature,
            response_json_schema: &chat_req.response_json_schema,
            stream: true,
        };
        match serde_json::to_value(&payload) {
            Ok(value) => value,
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing OS native bridge payload");
                serde_json::Value::Object(serde_json::Map::new())
            }
        }
    }

    /// Initiates a correlated streaming generation session for `chat_req`.
    ///
    /// When a request-dispatch handler (`set_request_dispatch_handler`) is registered on [`SharedOsSystemRuntimeRegistry`],
    /// registers a pending streaming request and returns an `OsStreamingGenerationHandle` that yields real-time
    /// [`TokenEvent::Content`] deltas pushed via [`SharedOsSystemRuntimeRegistry::push_streaming_delta`].
    ///
    /// # Errors
    /// Returns an error string if the OS runtime is unavailable or request dispatch fails.
    pub fn generate_stream(
        &self,
        chat_req: &OsSystemChatRequest,
    ) -> Result<Box<dyn GenerationHandle>, String> {
        let wire_payload = Self::build_native_bridge_payload(chat_req);
        tracing::trace!(
            request_id = %chat_req.request_id,
            preset = %chat_req.preset.canonical_catalogue_id(),
            payload_keys = wire_payload.as_object().map_or(0, serde_json::Map::len),
            "dispatching OS system model streaming request"
        );
        let dispatch_opt = match self.registry.request_dispatch_handler.read() {
            Ok(guard) => guard.clone(),
            Err(err) => {
                tracing::warn!(error = %err, "request_dispatch_handler lock poisoned in generate_stream");
                None
            }
        };
        let use_host_poll_stream = dispatch_opt.is_none()
            && !self.registry.has_custom_handler()
            && !self.registry.has_bridged_response(chat_req.preset)
            && self.registry.is_host_bridge_polling_enabled();

        if dispatch_opt.is_some() || use_host_poll_stream {
            match self.registry.status_for(chat_req.preset) {
                OsSystemRuntimeStatus::Ready { .. } => {}
                OsSystemRuntimeStatus::Downloading { detail } => {
                    return Err(format!(
                        "OS local model '{}' is still downloading in the background: {detail}",
                        chat_req.preset.canonical_catalogue_id()
                    ));
                }
                OsSystemRuntimeStatus::Unavailable { reason, detail } => {
                    return Err(format!(
                        "OS local model '{}' is unavailable on this device ({reason}): {detail}",
                        chat_req.preset.canonical_catalogue_id()
                    ));
                }
            }
            let mut dispatched_req = chat_req.clone();
            let req_id = self
                .registry
                .register_pending_request_mut(&mut dispatched_req);
            if let Some(dispatch_fn) = dispatch_opt {
                self.registry.mark_request_dispatched(&req_id);
                if let Err(err_msg) = dispatch_fn(&dispatched_req) {
                    self.registry.fail_streaming_request(&req_id, &err_msg);
                    self.registry.remove_pending_request(&req_id);
                    return Err(err_msg);
                }
            }
            let state_arc = self
                .registry
                .get_pending_state(&req_id)
                .ok_or_else(|| format!("pending OS request '{req_id}' missing after dispatch"))?;
            return Ok(Box::new(OsStreamingGenerationHandle {
                request_id: req_id,
                state: state_arc,
                registry: Arc::clone(&self.registry),
            }));
        }

        let mut dispatched_req = chat_req.clone();
        let req_id = self
            .registry
            .register_pending_request_mut(&mut dispatched_req);
        match self.registry.generate(&dispatched_req) {
            Ok(text) => {
                if !self
                    .registry
                    .apply_stream_event(OsSystemStreamEvent::Delta {
                        request_id: req_id.clone(),
                        delta: text,
                    })
                {
                    tracing::debug!(request_id = %req_id, "OS stream delta ignored on closed request");
                }
                if !self
                    .registry
                    .apply_stream_event(OsSystemStreamEvent::Complete {
                        request_id: req_id.clone(),
                        final_text: None,
                    })
                {
                    tracing::debug!(request_id = %req_id, "OS stream completion ignored on closed request");
                }
                let state_arc = self.registry.get_pending_state(&req_id).ok_or_else(|| {
                    format!("pending OS request '{req_id}' missing after completion")
                })?;
                Ok(Box::new(OsStreamingGenerationHandle {
                    request_id: req_id,
                    state: state_arc,
                    registry: Arc::clone(&self.registry),
                }))
            }
            Err(err_msg) => {
                self.registry.fail_streaming_request(&req_id, &err_msg);
                self.registry.remove_pending_request(&req_id);
                Err(err_msg)
            }
        }
    }
}

fn render_message_text(msg: &Message) -> String {
    let mut parts = Vec::with_capacity(msg.content.len());
    for part in &msg.content {
        match part {
            ContentPart::Text(text) => parts.push(text.clone()),
            ContentPart::ToolCall {
                name, arguments, ..
            } => parts.push(format!(
                "<tool_call>{{\"name\":\"{name}\",\"arguments\":{arguments}}}</tool_call>"
            )),
            ContentPart::ToolResult { output, .. } => parts.push(output.clone()),
            ContentPart::Reasoning(_) => {}
        }
    }
    parts.join("\n")
}

impl InferenceBackend for OsSystemInferenceBackend {
    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let chat_req = self.build_chat_request(&req);
        let backend = self.clone();
        Box::pin(async move { backend.generate_stream(&chat_req) })
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.resolved_id
    }
}

/// Builds a [`CatalogueListing`] row for an [`OsSystemModelEntryConfig`].
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn build_os_system_catalogue_listing(
    os_entry: &OsSystemModelEntryConfig,
    tiers_cfg: &flm_config::ModelTiersConfig,
    registry: &SharedOsSystemRuntimeRegistry,
) -> CatalogueListing {
    let id = os_entry.resolved_id();
    let display_name = os_entry.resolved_display_name();
    let availability = registry.status_for(os_entry.preset);
    let active_tiers = tiers_cfg.active.active_slots_for_model(&id);
    let mut candidate_set = os_entry.candidate_tiers.clone();
    if candidate_set.is_empty() {
        candidate_set.insert(flm_config::ModelTierSlot::Tiny);
    }
    for &act in &active_tiers {
        candidate_set.insert(act);
    }
    let mut use_cases = os_entry.use_case_tags.clone();
    if use_cases.is_empty() {
        use_cases.insert(flm_config::ModelUseCaseTag::GeneralChat);
        use_cases.insert(flm_config::ModelUseCaseTag::ToolUse);
    }
    let modality = ModelModalityCapabilities {
        supports_vision: false,
        supports_audio: false,
        supports_video: false,
        supports_audio_out: false,
        supports_image_out: false,
        supports_thinking: false,
        supports_tools: os_entry.resolved_supports_tools(),
    };
    let synthetic_entry = ModelEntry {
        id: id.clone(),
        path: std::path::PathBuf::from(format!("os://{}", os_entry.preset.system_model_slug())),
        status: availability.to_catalogue_status(),
        disk_usage_bytes: 0,
        spec: None,
        status_message: Some(availability.status_message()),
    };

    CatalogueListing {
        id,
        display_name,
        hub_repo: None,
        installed: Some(synthetic_entry),
        remote_endpoint: None,
        os_system_model: Some(os_entry.clone()),
        runtime_descriptor: ModelRuntimeDescriptor::OsSystem {
            config: os_entry.clone(),
            availability,
        },
        modality,
        active_tiers,
        candidate_tiers: candidate_set.into_iter().collect(),
        use_case_tags: use_cases.into_iter().collect(),
        context_window: os_entry.resolved_context_window(),
        weight_bytes: 0,
        size_tag: OS_SYSTEM_MODEL_SIZE_TAG.to_owned(),
    }
}
