#![forbid(unsafe_code)]
//! Dynamic `ChatApp`-backed [`MontyHostBridgeProvider`] for [`crate::terminal::ConcurrentTerminalSession`] (`L181.B`).

use std::{collections::BTreeSet, sync::Arc};

use flm_agent::{
    Decision, GenerateRequest, Message, Role, TokenCount, TokenEvent,
    terminal::{
        MontyAgentBridgeMethod, MontyHostBridgeError, MontyHostBridgeProvider,
        MontyLlmBridgeMethod, MontyMobileBridgeMethod, MontyModelDescriptor,
    },
    types::ToolName,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ChatApp;

const NS_LLM: &str = "llm";
const NS_AGENT: &str = "agent";
const NS_MOBILE: &str = "mobile";
const CATEGORY_REMOTE: &str = "remote";
const HEADLESS_NOOP_MODEL_ID: &str = "headless-noop";
const UNCONFIGURED_MODEL_ID: &str = crate::names::MODEL_ID_UNCONFIGURED;
const MODEL_SELECTOR_AUTO: &str = crate::backend::MODEL_SELECTOR_AUTO;
const MODEL_PREFIX_CLOUD: &str = "cloud:";
const MODEL_PREFIX_REMOTE: &str = "remote:";
const MSG_NO_MODEL_INSTALLED_OR_ACTIVE: &str = "No model is installed or active on this host";
const DEFAULT_BRIDGE_MAX_TOKENS: u32 = 256;
const PARAM_KEY_MODE: &str = "mode";
const ANDROID_MODE_START_ACTIVITY: &str = "start_activity";
const ANDROID_MODE_START_ACTIVITY_FOR_RESULT: &str = "start_activity_for_result";
const ANDROID_MODE_SEND_BROADCAST: &str = "send_broadcast";
const ANDROID_MODE_QUERY_HANDLERS: &str = "query_handlers";

#[derive(Debug, Deserialize)]
struct LlmBridgeParams {
    #[serde(default)]
    prompt: String,
    messages: Option<Vec<LlmBridgeChatMessage>>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    tier: Option<String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    prompts: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LlmBridgeChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct LlmChatBridgeResponse {
    content: String,
    model: String,
}

/// Dynamic [`MontyHostBridgeProvider`] routing `llm.*`, `agent.*`, and `mobile.*` calls to [`ChatApp`] (`L181.B`).
#[derive(Clone)]
pub struct ChatAppMontyHostBridge {
    app: ChatApp,
}

impl std::fmt::Debug for ChatAppMontyHostBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatAppMontyHostBridge")
            .field("workdir", &self.app.workdir())
            .finish_non_exhaustive()
    }
}

impl ChatAppMontyHostBridge {
    /// Creates a new dynamic bridge bound to `app`.
    #[must_use]
    pub const fn new(app: ChatApp) -> Self {
        Self { app }
    }

    fn run_future_blocking<F: Future>(fut: F) -> F::Output {
        #[cfg(not(target_arch = "wasm32"))]
        {
            match tokio::runtime::Handle::try_current() {
                Ok(handle)
                    if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
                {
                    tokio::task::block_in_place(|| handle.block_on(fut))
                }
                Ok(_current_thread) => futures::executor::block_on(fut),
                Err(err) => {
                    tracing::trace!(error = %err, "No active tokio runtime for host bridge call; using futures block_on");
                    futures::executor::block_on(fut)
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            futures::executor::block_on(fut)
        }
    }

    fn invoke_registered_tool(
        &self,
        namespace: &'static str,
        method: &'static str,
        tool_name_str: &str,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        let tools = self.app.tools();
        let tool_name = ToolName::new(tool_name_str);
        let Some(tool) = tools.get(&tool_name) else {
            return Err(MontyHostBridgeError::unavailable(
                namespace,
                method,
                format!("tool '{tool_name_str}' is not registered on this host"),
            ));
        };
        let policy = tools.effective_policy();
        let decision = policy.decide_resources_for_args(
            &tool_name,
            tool.permission(),
            params,
            policy.active_workspace.as_deref(),
            None,
        );
        if decision != Decision::Approve {
            return Err(MontyHostBridgeError::failed(
                namespace,
                method,
                format!(
                    "tool '{tool_name_str}' ({}) requires explicit user permission grant",
                    tool.permission()
                ),
            ));
        }
        Self::run_future_blocking(tool.execute(params)).map_err(|err| match err {
            flm_agent::ToolError::Unavailable { detail, .. } => {
                MontyHostBridgeError::unavailable(namespace, method, detail)
            }
            other => MontyHostBridgeError::failed(namespace, method, other.to_string()),
        })
    }

    fn is_placeholder_model_id(model_id: &str) -> bool {
        let trimmed = model_id.trim();
        trimmed == HEADLESS_NOOP_MODEL_ID || trimmed == UNCONFIGURED_MODEL_ID
    }

    fn resolve_llm_backend(
        &self,
        method: MontyLlmBridgeMethod,
        requested: Option<&str>,
    ) -> Result<(Arc<dyn flm_agent::InferenceBackend>, String), MontyHostBridgeError> {
        let requested_clean = requested
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case(MODEL_SELECTOR_AUTO));
        if let Some(req) = requested_clean {
            let cfg = self.app.config_snapshot();
            let tier_candidate = req
                .strip_prefix(crate::backend::MODEL_SELECTOR_TIER_PREFIX)
                .unwrap_or(req)
                .trim();
            let effective_lookup = match tier_candidate.parse::<flm_config::ModelTierSlot>() {
                Ok(slot) => match cfg.model_tiers.active.get(slot) {
                    Some(assigned) if !assigned.trim().is_empty() => assigned.trim().to_owned(),
                    _ => {
                        return Err(MontyHostBridgeError::unavailable(
                            NS_LLM,
                            method.as_str(),
                            format!("requested model tier '{req}' has no active model configured"),
                        ));
                    }
                },
                Err(err) => {
                    tracing::trace!(
                        selector = %tier_candidate,
                        error = %err,
                        "requested llm model selector is not a ModelTierSlot; resolving as literal model ID"
                    );
                    req.to_owned()
                }
            };
            let unprefixed = effective_lookup
                .strip_prefix(MODEL_PREFIX_CLOUD)
                .or_else(|| effective_lookup.strip_prefix(MODEL_PREFIX_REMOTE))
                .unwrap_or(&effective_lookup)
                .trim();

            if let Some(found) = self
                .app
                .inner()
                .backend_router
                .registered_backend_for_model(&effective_lookup)
                .or_else(|| {
                    self.app
                        .inner()
                        .backend_router
                        .registered_backend_for_model(unprefixed)
                })
                && !Self::is_placeholder_model_id(found.model_id())
            {
                let resolved_id = {
                    let mid = found.model_id().trim();
                    if mid.is_empty() {
                        effective_lookup
                    } else {
                        mid.to_owned()
                    }
                };
                return Ok((found, resolved_id));
            }

            if let Some(found) = self
                .app
                .inner()
                .execution_context
                .subagent_supervisor
                .registered_model_backend(&effective_lookup)
                .or_else(|| {
                    self.app
                        .inner()
                        .execution_context
                        .subagent_supervisor
                        .registered_model_backend(unprefixed)
                })
                && !Self::is_placeholder_model_id(found.model_id())
            {
                let resolved_id = {
                    let mid = found.model_id().trim();
                    if mid.is_empty() {
                        effective_lookup
                    } else {
                        mid.to_owned()
                    }
                };
                return Ok((found, resolved_id));
            }

            let active = self.app.inner().backend_router.active_backend();
            let active_mid = active.model_id().trim().to_owned();
            if !active_mid.is_empty()
                && !Self::is_placeholder_model_id(&active_mid)
                && (active_mid.eq_ignore_ascii_case(&effective_lookup)
                    || active_mid.eq_ignore_ascii_case(unprefixed))
            {
                return Ok((active, active_mid));
            }

            if let Some(remote_entry) = cfg.model_tiers.find_remote_model(unprefixed) {
                let resolved = self.app.resolve_turn_tier_backend(&effective_lookup);
                let resolved_mid = resolved.model_id().trim().to_owned();
                let matches_remote = !resolved_mid.is_empty()
                    && !Self::is_placeholder_model_id(&resolved_mid)
                    && (resolved_mid.eq_ignore_ascii_case(unprefixed)
                        || resolved_mid.eq_ignore_ascii_case(&remote_entry.resolved_id())
                        || resolved_mid.eq_ignore_ascii_case(&remote_entry.remote_model_id));
                if matches_remote {
                    return Ok((resolved, resolved_mid));
                }
            }

            let installed_but_unmounted = self.list_models()?.into_iter().any(|m| {
                m.loaded
                    && (m.id.eq_ignore_ascii_case(&effective_lookup)
                        || m.id.eq_ignore_ascii_case(unprefixed))
            });
            if installed_but_unmounted {
                return Err(MontyHostBridgeError::unavailable(
                    NS_LLM,
                    method.as_str(),
                    format!(
                        "requested model '{req}' is installed in the catalogue but not currently mounted; switch to or mount '{req}' first"
                    ),
                ));
            }

            return Err(MontyHostBridgeError::unavailable(
                NS_LLM,
                method.as_str(),
                format!(
                    "requested model '{req}' is not installed, configured, or ready on this host"
                ),
            ));
        }

        let active = self.app.inner().backend_router.active_backend();
        let raw_model_id = active.model_id().trim().to_owned();
        if Self::is_placeholder_model_id(&raw_model_id) {
            return Err(MontyHostBridgeError::unavailable(
                NS_LLM,
                method.as_str(),
                MSG_NO_MODEL_INSTALLED_OR_ACTIVE,
            ));
        }
        let model_id = if raw_model_id.is_empty() {
            let discovered = self
                .list_models()?
                .into_iter()
                .find(|m| m.loaded)
                .map(|m| m.id);
            let Some(resolved) = discovered else {
                return Err(MontyHostBridgeError::unavailable(
                    NS_LLM,
                    method.as_str(),
                    MSG_NO_MODEL_INSTALLED_OR_ACTIVE,
                ));
            };
            resolved
        } else {
            raw_model_id
        };
        Ok((active, model_id))
    }

    fn generate_single(
        backend: &Arc<dyn flm_agent::InferenceBackend>,
        method: MontyLlmBridgeMethod,
        messages: Vec<Message>,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<String, MontyHostBridgeError> {
        let req = GenerateRequest {
            messages,
            temperature,
            max_tokens: Some(TokenCount::new(max_tokens)),
            ..GenerateRequest::default()
        };
        Self::run_future_blocking(async {
            let mut handle = backend
                .generate(req)
                .await
                .map_err(|e| MontyHostBridgeError::failed(NS_LLM, method.as_str(), e))?;
            let mut text = String::new();
            while let Some(ev) = handle.next_event().await {
                match ev {
                    TokenEvent::Content(tok) => text.push_str(&tok),
                    TokenEvent::Finish => break,
                    TokenEvent::Error(err) => {
                        return Err(MontyHostBridgeError::failed(NS_LLM, method.as_str(), err));
                    }
                    TokenEvent::Queued { .. }
                    | TokenEvent::Prefill { .. }
                    | TokenEvent::Reasoning(_) => {}
                }
            }
            Ok(text)
        })
    }
}

impl MontyHostBridgeProvider for ChatAppMontyHostBridge {
    fn list_models(&self) -> Result<Vec<MontyModelDescriptor>, MontyHostBridgeError> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();

        match self.app.catalogue().try_read() {
            Ok(cat) => {
                for entry in cat.list_models() {
                    if seen.insert(entry.id.clone()) {
                        let category = entry.spec.as_ref().map(|spec| spec.arch.to_string());
                        out.push(MontyModelDescriptor {
                            id: entry.id.clone(),
                            display_name: entry.id,
                            category,
                            loaded: entry.status.is_ready(),
                        });
                    }
                }
            }
            Err(err) => {
                return Err(MontyHostBridgeError::unavailable(
                    NS_LLM,
                    MontyLlmBridgeMethod::Models.as_str(),
                    format!("model catalogue is temporarily locked ({err})"),
                ));
            }
        }

        match self.app.config_service().snapshot() {
            Ok(snap) => {
                for remote in &snap.config.model_tiers.remote_models {
                    if !remote.id.trim().is_empty() && seen.insert(remote.id.clone()) {
                        let display = match remote.display_name.as_deref() {
                            Some(name) if !name.trim().is_empty() => name.to_owned(),
                            _ => remote.id.clone(),
                        };
                        out.push(MontyModelDescriptor {
                            id: remote.id.clone(),
                            display_name: display,
                            category: Some(CATEGORY_REMOTE.to_owned()),
                            loaded: true,
                        });
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "ChatAppMontyHostBridge config snapshot skipped");
            }
        }

        Ok(out)
    }

    fn call_llm(
        &self,
        method: MontyLlmBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        if method == MontyLlmBridgeMethod::Models {
            let models = self.list_models()?;
            return serde_json::to_value(models)
                .map_err(|e| MontyHostBridgeError::failed(NS_LLM, method.as_str(), e.to_string()));
        }
        let parsed: LlmBridgeParams = serde_json::from_value(params.clone())
            .map_err(|e| MontyHostBridgeError::failed(NS_LLM, method.as_str(), e.to_string()))?;
        let requested_model = parsed
            .model
            .as_deref()
            .or(parsed.model_id.as_deref())
            .or(parsed.tier.as_deref());
        let (backend, model_id) = self.resolve_llm_backend(method, requested_model)?;
        let temperature = parsed.temperature.unwrap_or(0.0);
        let max_tokens = parsed.max_tokens.unwrap_or(DEFAULT_BRIDGE_MAX_TOKENS);

        match method {
            MontyLlmBridgeMethod::Models => serde_json::to_value(self.list_models()?)
                .map_err(|e| MontyHostBridgeError::failed(NS_LLM, method.as_str(), e.to_string())),
            MontyLlmBridgeMethod::Embed => Err(MontyHostBridgeError::unavailable(
                NS_LLM,
                method.as_str(),
                "embedding endpoint is not configured for interactive REPL calls",
            )),
            MontyLlmBridgeMethod::Batch => {
                let prompts = if parsed.inputs.is_empty() {
                    parsed.prompts
                } else {
                    parsed.inputs
                };
                let mut results = Vec::with_capacity(prompts.len());
                for p in prompts {
                    results.push(Self::generate_single(
                        &backend,
                        method,
                        vec![Message::user(p)],
                        temperature,
                        max_tokens,
                    )?);
                }
                serde_json::to_value(results).map_err(|e| {
                    MontyHostBridgeError::failed(NS_LLM, method.as_str(), e.to_string())
                })
            }
            MontyLlmBridgeMethod::Chat => {
                let msgs = match parsed.messages {
                    Some(items) if !items.is_empty() => items
                        .into_iter()
                        .map(|m| match m.role.as_str() {
                            "system" => Message::new(Role::System, m.content),
                            "assistant" => Message::new(Role::Assistant, m.content),
                            _ => Message::user(m.content),
                        })
                        .collect(),
                    _ => vec![Message::user(parsed.prompt)],
                };
                let content =
                    Self::generate_single(&backend, method, msgs, temperature, max_tokens)?;
                serde_json::to_value(LlmChatBridgeResponse {
                    content,
                    model: model_id,
                })
                .map_err(|e| MontyHostBridgeError::failed(NS_LLM, method.as_str(), e.to_string()))
            }
            MontyLlmBridgeMethod::Generate
            | MontyLlmBridgeMethod::Complete
            | MontyLlmBridgeMethod::Query => {
                let text = Self::generate_single(
                    &backend,
                    method,
                    vec![Message::user(parsed.prompt)],
                    temperature,
                    max_tokens,
                )?;
                Ok(Value::String(text))
            }
        }
    }

    fn call_agent(
        &self,
        method: MontyAgentBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        let target_tool = match method {
            MontyAgentBridgeMethod::Run | MontyAgentBridgeMethod::Spawn => {
                let model_id = self.app.backend().model_id();
                if model_id.trim().is_empty() || Self::is_placeholder_model_id(model_id) {
                    return Err(MontyHostBridgeError::unavailable(
                        NS_AGENT,
                        method.as_str(),
                        "no active inference backend available for subagent execution",
                    ));
                }
                flm_agent::tools::TOOL_NAME_SPAWN_SUBAGENT
            }
            MontyAgentBridgeMethod::ConsultAdvisor => flm_agent::tools::TOOL_NAME_CONSULT_ADVISOR,
            MontyAgentBridgeMethod::Status => flm_agent::tools::TOOL_NAME_RUNTIME_STATUS,
        };
        self.invoke_registered_tool(NS_AGENT, method.as_str(), target_tool, params)
    }

    fn call_mobile(
        &self,
        method: MontyMobileBridgeMethod,
        params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        if self.app.host_device_bridge().is_none() {
            return Err(MontyHostBridgeError::unavailable(
                NS_MOBILE,
                method.as_str(),
                "no mobile platform intent bridge attached to this host",
            ));
        }
        let implicit_mode = match method {
            MontyMobileBridgeMethod::StartActivity => Some(ANDROID_MODE_START_ACTIVITY),
            MontyMobileBridgeMethod::StartActivityForResult => {
                Some(ANDROID_MODE_START_ACTIVITY_FOR_RESULT)
            }
            MontyMobileBridgeMethod::SendBroadcast => Some(ANDROID_MODE_SEND_BROADCAST),
            MontyMobileBridgeMethod::QueryHandlers => Some(ANDROID_MODE_QUERY_HANDLERS),
            _ => None,
        };
        let target_tool = match method {
            MontyMobileBridgeMethod::DeviceInfo => flm_agent::tools::TOOL_NAME_DEVICE_INFO,
            MontyMobileBridgeMethod::DeviceStatus => flm_agent::tools::TOOL_NAME_DEVICE_STATUS,
            MontyMobileBridgeMethod::AndroidIntent
            | MontyMobileBridgeMethod::StartActivity
            | MontyMobileBridgeMethod::StartActivityForResult
            | MontyMobileBridgeMethod::SendBroadcast
            | MontyMobileBridgeMethod::QueryHandlers => flm_agent::tools::TOOL_NAME_ANDROID_INTENT,
            MontyMobileBridgeMethod::SubscribeBroadcast => {
                flm_agent::tools::TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE
            }
            MontyMobileBridgeMethod::IosShortcut => flm_agent::tools::TOOL_NAME_IOS_SHORTCUT,
            MontyMobileBridgeMethod::IosLiveActivity => {
                flm_agent::tools::TOOL_NAME_IOS_LIVE_ACTIVITY
            }
            MontyMobileBridgeMethod::PollEvents => flm_agent::tools::TOOL_NAME_MOBILE_EVENTS_POLL,
            MontyMobileBridgeMethod::ReplyAiIntent => flm_agent::tools::TOOL_NAME_AI_INTENT_REPLY,
            MontyMobileBridgeMethod::ExternalIntent => flm_agent::tools::TOOL_NAME_EXTERNAL_INTENT,
            MontyMobileBridgeMethod::MediaOcr => flm_agent::tools::TOOL_NAME_MEDIA_OCR,
            MontyMobileBridgeMethod::CalendarQuery => flm_agent::tools::TOOL_NAME_CALENDAR_QUERY,
            MontyMobileBridgeMethod::CalendarCreate => flm_agent::tools::TOOL_NAME_CALENDAR_CREATE,
            MontyMobileBridgeMethod::ContactsSearch => flm_agent::tools::TOOL_NAME_CONTACTS_SEARCH,
            MontyMobileBridgeMethod::ContactsCreate => flm_agent::tools::TOOL_NAME_CONTACTS_CREATE,
            MontyMobileBridgeMethod::DeviceLocation => flm_agent::tools::TOOL_NAME_DEVICE_LOCATION,
            MontyMobileBridgeMethod::HealthSummary => flm_agent::tools::TOOL_NAME_HEALTH_SUMMARY,
        };
        if let Some(mode_str) = implicit_mode {
            let mut enriched = match params {
                Value::Object(map) => map.clone(),
                _ => serde_json::Map::new(),
            };
            enriched
                .entry(PARAM_KEY_MODE.to_owned())
                .or_insert_with(|| Value::String(mode_str.to_owned()));
            let enriched_val = Value::Object(enriched);
            return self.invoke_registered_tool(
                NS_MOBILE,
                method.as_str(),
                target_tool,
                &enriched_val,
            );
        }
        self.invoke_registered_tool(NS_MOBILE, method.as_str(), target_tool, params)
    }
}
