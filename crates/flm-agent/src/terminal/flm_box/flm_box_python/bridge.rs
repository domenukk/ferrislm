#![forbid(unsafe_code)]
//! Dynamic host bridge contracts for `llm.*`, `agent.*`/`agents.*`, and `mobile.*` inside
//! [`crate::terminal::MontyReplEngine`] and `flm-box` Python (`L181.B`).

use std::fmt;

use monty_types::{ExcType, ExtFunctionResult, MontyException, MontyObject};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

const ERR_PREFIX_UNAVAILABLE: &str = "HostBridgeUnavailableError";
const ERR_PREFIX_FAILED: &str = "HostBridgeExecutionError";

/// Descriptor for a single dynamically registered model returned by `llm.models()` (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MontyModelDescriptor {
    /// Registered model identifier.
    pub id: String,
    /// Human-readable label.
    pub display_name: String,
    /// Optional architecture/provider category.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// True if currently resident/loaded in the active backend.
    pub loaded: bool,
}

/// Typed error returned by [`MontyHostBridgeProvider`] callbacks (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MontyHostBridgeError {
    /// Requested namespace/method has no attached runtime provider.
    #[error("{ERR_PREFIX_UNAVAILABLE}: {namespace}.{method}() unavailable ({reason})")]
    Unavailable {
        /// Bridge namespace (`"llm"`, `"agent"`, or `"mobile"`).
        namespace: &'static str,
        /// Canonical method name.
        method: &'static str,
        /// Diagnostic detail.
        reason: String,
    },
    /// Attached provider rejected arguments or failed during execution.
    #[error("{ERR_PREFIX_FAILED}: {namespace}.{method}() failed: {message}")]
    ExecutionFailed {
        /// Bridge namespace (`"llm"`, `"agent"`, or `"mobile"`).
        namespace: &'static str,
        /// Canonical method name.
        method: &'static str,
        /// Diagnostic message.
        message: String,
    },
}

impl MontyHostBridgeError {
    /// Constructs a typed [`Self::Unavailable`] error.
    #[must_use]
    pub fn unavailable(
        namespace: &'static str,
        method: &'static str,
        reason: impl Into<String>,
    ) -> Self {
        Self::Unavailable {
            namespace,
            method,
            reason: reason.into(),
        }
    }

    /// Constructs a typed [`Self::ExecutionFailed`] error.
    #[must_use]
    pub fn failed(
        namespace: &'static str,
        method: &'static str,
        message: impl Into<String>,
    ) -> Self {
        Self::ExecutionFailed {
            namespace,
            method,
            message: message.into(),
        }
    }

    pub(crate) fn into_monty_exception(self) -> MontyException {
        MontyException::new(ExcType::RuntimeError, Some(self.to_string()))
    }
}

/// Strongly-typed `llm.*` bridge methods callable from [`crate::terminal::MontyReplEngine`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MontyLlmBridgeMethod {
    /// `llm.models()`
    Models,
    /// `llm.chat(...)`
    Chat,
    /// `llm.generate(...)`
    Generate,
    /// `llm.complete(...)`
    Complete,
    /// `llm.query(...)`
    Query,
    /// `llm.batch(...)`
    Batch,
    /// `llm.embed(...)`
    Embed,
}

impl MontyLlmBridgeMethod {
    /// Returns the canonical method name without the `llm.` prefix.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Models => "models",
            Self::Chat => "chat",
            Self::Generate => "generate",
            Self::Complete => "complete",
            Self::Query => "query",
            Self::Batch => "batch",
            Self::Embed => "embed",
        }
    }

    pub(crate) fn from_rewritten_name(name: &str) -> Option<Self> {
        match name {
            "__llm_models" | "llm.models" => Some(Self::Models),
            "__llm_chat" | "llm.chat" => Some(Self::Chat),
            "__llm_generate" | "llm.generate" => Some(Self::Generate),
            "__llm_complete" | "llm.complete" => Some(Self::Complete),
            "__llm_query" | "llm.query" | "llm_query" => Some(Self::Query),
            "__llm_batch" | "llm.batch" | "llm_batch" => Some(Self::Batch),
            "__llm_embed" | "llm.embed" => Some(Self::Embed),
            _ => None,
        }
    }
}

impl fmt::Display for MontyLlmBridgeMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed `agent.*` / `agents.*` bridge methods callable from [`crate::terminal::MontyReplEngine`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MontyAgentBridgeMethod {
    /// `agent.run(...)` / `agents.run(...)`
    Run,
    /// `agent.spawn(...)` / `agents.spawn(...)`
    Spawn,
    /// `agent.consult_advisor(...)` / `agents.consult_advisor(...)`
    ConsultAdvisor,
    /// `agent.status(...)` / `agents.status(...)`
    Status,
}

impl MontyAgentBridgeMethod {
    /// Returns the canonical method name without the `agent.` prefix.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Spawn => "spawn",
            Self::ConsultAdvisor => "consult_advisor",
            Self::Status => "status",
        }
    }

    pub(crate) fn from_rewritten_name(name: &str) -> Option<Self> {
        match name {
            "__agent_run" | "agent.run" | "agents.run" => Some(Self::Run),
            "__agent_spawn" | "agent.spawn" | "agents.spawn" | "spawn_agent" => Some(Self::Spawn),
            "__agent_consult_advisor" | "agent.consult_advisor" | "agents.consult_advisor" => {
                Some(Self::ConsultAdvisor)
            }
            "__agent_status" | "agent.status" | "agents.status" => Some(Self::Status),
            _ => None,
        }
    }
}

impl fmt::Display for MontyAgentBridgeMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strongly-typed `mobile.*` bridge methods callable from [`crate::terminal::MontyReplEngine`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MontyMobileBridgeMethod {
    /// `mobile.device_info()`
    DeviceInfo,
    /// `mobile.device_status()`
    DeviceStatus,
    /// `mobile.android_intent(...)`
    AndroidIntent,
    /// `mobile.start_activity(...)`
    StartActivity,
    /// `mobile.start_activity_for_result(...)`
    StartActivityForResult,
    /// `mobile.send_broadcast(...)`
    SendBroadcast,
    /// `mobile.query_handlers(...)`
    QueryHandlers,
    /// `mobile.subscribe_broadcast(...)`
    SubscribeBroadcast,
    /// `mobile.ios_shortcut(...)`
    IosShortcut,
    /// `mobile.ios_live_activity(...)`
    IosLiveActivity,
    /// `mobile.poll_events()`
    PollEvents,
    /// `mobile.reply_ai_intent(...)`
    ReplyAiIntent,
    /// `mobile.external_intent(...)`
    ExternalIntent,
    /// `mobile.media_ocr(...)`
    MediaOcr,
    /// `mobile.calendar_query(...)`
    CalendarQuery,
    /// `mobile.calendar_create(...)`
    CalendarCreate,
    /// `mobile.contacts_search(...)`
    ContactsSearch,
    /// `mobile.contacts_create(...)`
    ContactsCreate,
    /// `mobile.device_location(...)`
    DeviceLocation,
    /// `mobile.health_summary(...)`
    HealthSummary,
}

impl MontyMobileBridgeMethod {
    /// Returns the canonical method name without the `mobile.` prefix.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceInfo => "device_info",
            Self::DeviceStatus => "device_status",
            Self::AndroidIntent => "android_intent",
            Self::StartActivity => "start_activity",
            Self::StartActivityForResult => "start_activity_for_result",
            Self::SendBroadcast => "send_broadcast",
            Self::QueryHandlers => "query_handlers",
            Self::SubscribeBroadcast => "subscribe_broadcast",
            Self::IosShortcut => "ios_shortcut",
            Self::IosLiveActivity => "ios_live_activity",
            Self::PollEvents => "poll_events",
            Self::ReplyAiIntent => "reply_ai_intent",
            Self::ExternalIntent => "external_intent",
            Self::MediaOcr => "media_ocr",
            Self::CalendarQuery => "calendar_query",
            Self::CalendarCreate => "calendar_create",
            Self::ContactsSearch => "contacts_search",
            Self::ContactsCreate => "contacts_create",
            Self::DeviceLocation => "device_location",
            Self::HealthSummary => "health_summary",
        }
    }

    pub(crate) fn from_rewritten_name(name: &str) -> Option<Self> {
        match name {
            "device_info" | "mobile.device_info" => Some(Self::DeviceInfo),
            "device_status" | "mobile.device_status" => Some(Self::DeviceStatus),
            "android_intent" | "mobile.android_intent" => Some(Self::AndroidIntent),
            "__mobile_start_activity" | "mobile.start_activity" => Some(Self::StartActivity),
            "__mobile_start_activity_for_result" | "mobile.start_activity_for_result" => {
                Some(Self::StartActivityForResult)
            }
            "__mobile_send_broadcast" | "mobile.send_broadcast" => Some(Self::SendBroadcast),
            "__mobile_query_handlers" | "mobile.query_handlers" => Some(Self::QueryHandlers),
            "android_broadcast_subscribe"
            | "mobile.subscribe_broadcast"
            | "mobile.android_broadcast_subscribe" => Some(Self::SubscribeBroadcast),
            "ios_shortcut" | "mobile.ios_shortcut" => Some(Self::IosShortcut),
            "ios_live_activity" | "mobile.ios_live_activity" => Some(Self::IosLiveActivity),
            "mobile_events_poll" | "mobile.poll_events" | "mobile.mobile_events_poll" => {
                Some(Self::PollEvents)
            }
            "ai_intent_reply" | "mobile.reply_ai_intent" | "mobile.ai_intent_reply" => {
                Some(Self::ReplyAiIntent)
            }
            "external_intent" | "mobile.external_intent" => Some(Self::ExternalIntent),
            "media_ocr" | "mobile.media_ocr" => Some(Self::MediaOcr),
            "calendar_query" | "mobile.calendar_query" => Some(Self::CalendarQuery),
            "calendar_create" | "mobile.calendar_create" => Some(Self::CalendarCreate),
            "contacts_search" | "mobile.contacts_search" => Some(Self::ContactsSearch),
            "contacts_create" | "mobile.contacts_create" => Some(Self::ContactsCreate),
            "device_location" | "mobile.device_location" => Some(Self::DeviceLocation),
            "health_summary" | "mobile.health_summary" => Some(Self::HealthSummary),
            _ => None,
        }
    }
}

impl fmt::Display for MontyMobileBridgeMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Dynamic host callback/catalogue provider for [`crate::terminal::MontyReplEngine`] (`L181.B`).
///
/// Implementations query real registered model catalogues, inference backends, subagent
/// supervisors, and mobile platform bridges dynamically — never returning hardcoded model lists.
pub trait MontyHostBridgeProvider: Send + Sync {
    /// Returns the currently registered models for `llm.models()`.
    ///
    /// # Errors
    /// Returns [`MontyHostBridgeError`] if querying the live catalogue fails.
    fn list_models(&self) -> Result<Vec<MontyModelDescriptor>, MontyHostBridgeError>;

    /// Invokes a non-listing `llm.*` bridge method (`chat`, `generate`, `complete`, `query`, `batch`, `embed`).
    ///
    /// # Errors
    /// Returns [`MontyHostBridgeError::Unavailable`] when no inference backend is attached.
    fn call_llm(
        &self,
        method: MontyLlmBridgeMethod,
        _params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        Err(MontyHostBridgeError::unavailable(
            "llm",
            method.as_str(),
            "no inference backend attached to this REPL session",
        ))
    }

    /// Invokes an `agent.*` / `agents.*` bridge method (`run`, `spawn`, `consult_advisor`, `status`).
    ///
    /// # Errors
    /// Returns [`MontyHostBridgeError::Unavailable`] when no agent supervisor is attached.
    fn call_agent(
        &self,
        method: MontyAgentBridgeMethod,
        _params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        Err(MontyHostBridgeError::unavailable(
            "agent",
            method.as_str(),
            "no agent supervisor attached to this REPL session",
        ))
    }

    /// Invokes a `mobile.*` platform bridge method (`start_activity`, `poll_events`, `device_status`, etc.).
    ///
    /// # Errors
    /// Returns [`MontyHostBridgeError::Unavailable`] when no mobile platform bridge is attached.
    fn call_mobile(
        &self,
        method: MontyMobileBridgeMethod,
        _params: &Value,
    ) -> Result<Value, MontyHostBridgeError> {
        Err(MontyHostBridgeError::unavailable(
            "mobile",
            method.as_str(),
            "no mobile device bridge attached to this REPL session",
        ))
    }
}

pub(crate) fn is_monty_host_bridge_function(name: &str) -> bool {
    MontyLlmBridgeMethod::from_rewritten_name(name).is_some()
        || MontyAgentBridgeMethod::from_rewritten_name(name).is_some()
        || MontyMobileBridgeMethod::from_rewritten_name(name).is_some()
}

fn marshal_bridge_call_params(
    positional_keys: &[&str],
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
) -> Value {
    let mut map = Map::new();
    for (idx, val) in args.iter().enumerate() {
        let json_val = crate::tools::python_bridge::monty_to_json(val);
        if let Some(&key) = positional_keys.get(idx) {
            map.insert(key.to_owned(), json_val);
        } else {
            map.insert(format!("arg_{idx}"), json_val);
        }
    }
    for (k, v) in kwargs {
        let key_str = k
            .as_ref()
            .as_str()
            .map_or_else(|| k.to_string(), str::to_owned);
        map.insert(key_str, crate::tools::python_bridge::monty_to_json(v));
    }
    Value::Object(map)
}

pub(crate) fn try_dispatch_monty_host_bridge(
    function_name: &str,
    args: &[MontyObject],
    kwargs: &[(MontyObject, MontyObject)],
    host_bridge: Option<&dyn MontyHostBridgeProvider>,
) -> Option<ExtFunctionResult> {
    if let Some(llm_method) = MontyLlmBridgeMethod::from_rewritten_name(function_name) {
        if llm_method == MontyLlmBridgeMethod::Models {
            let Some(provider) = host_bridge else {
                return Some(ExtFunctionResult::Return(MontyObject::list(Vec::new())));
            };
            let result = match provider.list_models() {
                Ok(models) => match serde_json::to_value(&models) {
                    Ok(val) => {
                        ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&val))
                    }
                    Err(err) => ExtFunctionResult::Error(
                        MontyHostBridgeError::failed(
                            "llm",
                            llm_method.as_str(),
                            format!("failed serializing model descriptors: {err}"),
                        )
                        .into_monty_exception(),
                    ),
                },
                Err(err) => ExtFunctionResult::Error(err.into_monty_exception()),
            };
            return Some(result);
        }
        let Some(provider) = host_bridge else {
            return Some(ExtFunctionResult::Error(
                MontyHostBridgeError::unavailable(
                    "llm",
                    llm_method.as_str(),
                    "no host bridge provider registered on MontyReplEngine",
                )
                .into_monty_exception(),
            ));
        };
        let keys: &[&str] = match llm_method {
            MontyLlmBridgeMethod::Models => &[],
            MontyLlmBridgeMethod::Embed => &["input", "model"],
            MontyLlmBridgeMethod::Batch => &["prompts", "model"],
            MontyLlmBridgeMethod::Chat
            | MontyLlmBridgeMethod::Generate
            | MontyLlmBridgeMethod::Complete
            | MontyLlmBridgeMethod::Query => &["prompt", "model", "think", "format"],
        };
        let params = marshal_bridge_call_params(keys, args, kwargs);
        let result = match provider.call_llm(llm_method, &params) {
            Ok(val) => ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&val)),
            Err(err) => ExtFunctionResult::Error(err.into_monty_exception()),
        };
        return Some(result);
    }

    if let Some(agent_method) = MontyAgentBridgeMethod::from_rewritten_name(function_name) {
        let Some(provider) = host_bridge else {
            return Some(ExtFunctionResult::Error(
                MontyHostBridgeError::unavailable(
                    "agent",
                    agent_method.as_str(),
                    "no host bridge provider registered on MontyReplEngine",
                )
                .into_monty_exception(),
            ));
        };
        let keys: &[&str] = match agent_method {
            MontyAgentBridgeMethod::Status => &[],
            MontyAgentBridgeMethod::ConsultAdvisor => &["question", "context"],
            MontyAgentBridgeMethod::Run | MontyAgentBridgeMethod::Spawn => {
                &["prompt", "role", "model_tier", "max_steps"]
            }
        };
        let params = marshal_bridge_call_params(keys, args, kwargs);
        let result = match provider.call_agent(agent_method, &params) {
            Ok(val) => ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&val)),
            Err(err) => ExtFunctionResult::Error(err.into_monty_exception()),
        };
        return Some(result);
    }

    if let Some(mobile_method) = MontyMobileBridgeMethod::from_rewritten_name(function_name) {
        let Some(provider) = host_bridge else {
            return Some(ExtFunctionResult::Error(
                MontyHostBridgeError::unavailable(
                    "mobile",
                    mobile_method.as_str(),
                    "no host bridge provider registered on MontyReplEngine",
                )
                .into_monty_exception(),
            ));
        };
        let keys: &[&str] = match mobile_method {
            MontyMobileBridgeMethod::DeviceInfo | MontyMobileBridgeMethod::DeviceStatus => &[],
            MontyMobileBridgeMethod::PollEvents => &["subscription_id", "drain"],
            MontyMobileBridgeMethod::DeviceLocation => &["include_reverse_geocode"],
            MontyMobileBridgeMethod::HealthSummary => &["start_date_iso", "end_date_iso"],
            MontyMobileBridgeMethod::StartActivity
            | MontyMobileBridgeMethod::StartActivityForResult
            | MontyMobileBridgeMethod::SendBroadcast => &[
                "action",
                "data_uri",
                "extras",
                "package_name",
                "component_name",
                "mime_type",
                "await_timeout_ms",
            ],
            MontyMobileBridgeMethod::AndroidIntent => &[
                "action",
                "data_uri",
                "extras",
                "mode",
                "package_name",
                "component_name",
                "mime_type",
                "await_timeout_ms",
            ],
            MontyMobileBridgeMethod::QueryHandlers => {
                &["action", "package_name", "data_uri", "mime_type"]
            }
            MontyMobileBridgeMethod::SubscribeBroadcast => &[
                "actions",
                "min_interval_ms",
                "sender_package_filter",
                "categories",
            ],
            MontyMobileBridgeMethod::IosShortcut => {
                &["name", "input", "wait_for_output", "await_timeout_ms"]
            }
            MontyMobileBridgeMethod::IosLiveActivity => &[
                "activity_id",
                "operation",
                "title",
                "subtitle",
                "progress",
                "badge_text",
            ],
            MontyMobileBridgeMethod::ReplyAiIntent => {
                &["intent_id", "replacement_text", "result_extras"]
            }
            MontyMobileBridgeMethod::ExternalIntent => &["kind", "target_uri", "title", "body"],
            MontyMobileBridgeMethod::MediaOcr => &["path_or_uri", "language_hint"],
            MontyMobileBridgeMethod::CalendarQuery => &[
                "start_time_iso",
                "end_time_iso",
                "calendar_name",
                "search_query",
                "limit",
            ],
            MontyMobileBridgeMethod::CalendarCreate => &[
                "title",
                "start_time_iso",
                "end_time_iso",
                "location",
                "attendees",
                "notes",
                "reminder_minutes",
            ],
            MontyMobileBridgeMethod::ContactsSearch => &["query", "organization", "limit"],
            MontyMobileBridgeMethod::ContactsCreate => {
                &["display_name", "phone", "email", "organization", "note"]
            }
        };
        let params = marshal_bridge_call_params(keys, args, kwargs);
        let result = match provider.call_mobile(mobile_method, &params) {
            Ok(val) => ExtFunctionResult::Return(crate::tools::python_bridge::json_to_monty(&val)),
            Err(err) => ExtFunctionResult::Error(err.into_monty_exception()),
        };
        return Some(result);
    }

    None
}
