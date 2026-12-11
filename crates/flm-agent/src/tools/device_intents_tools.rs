#![forbid(unsafe_code)]
//! `#[llm_tool]` implementations for mobile and OS intent tools.
//!
//! Includes Android Intents (`android_intent`), Android Broadcast Subscriptions
//! (`android_broadcast_subscribe`), iOS Shortcuts (`ios_shortcut`), iOS Live Activities (`ios_live_activity`),
//! Bidirectional AI Intent Replies (`ai_intent_reply`), and Mobile Event Polling (`mobile_events_poll`).

use serde::Deserialize;

use crate::{
    host_capabilities::CapabilitySet,
    permission::Permission,
    provenance::Provenance,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::device_intents::{
        AiIntentReplyArgs, AndroidBroadcastSubscribeArgs, AndroidIntentArgs, IosLiveActivityArgs,
        IosShortcutArgs, MobileEventsPollArgs, MobileIntentRuntimeHandle,
        TOOL_NAME_AI_INTENT_REPLY, TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE, TOOL_NAME_ANDROID_INTENT,
        TOOL_NAME_IOS_LIVE_ACTIVITY, TOOL_NAME_IOS_SHORTCUT, TOOL_NAME_MOBILE_EVENTS_POLL,
        replay_taint_if_flagged,
    },
    types::ToolName,
};

/// Canonical Monty Python `mobile.<method>` standard library alias table.
pub const MOBILE_PYTHON_METHOD_ALIASES: &[(&str, &str)] = &[
    ("mobile.device_info", "device_info"),
    ("mobile.device_status", "device_status"),
    ("mobile.android_intent", "android_intent"),
    ("mobile.start_activity", "__mobile_start_activity"),
    (
        "mobile.start_activity_for_result",
        "__mobile_start_activity_for_result",
    ),
    ("mobile.send_broadcast", "__mobile_send_broadcast"),
    ("mobile.query_handlers", "__mobile_query_handlers"),
    ("mobile.subscribe_broadcast", "android_broadcast_subscribe"),
    (
        "mobile.android_broadcast_subscribe",
        "android_broadcast_subscribe",
    ),
    ("mobile.ios_shortcut", "ios_shortcut"),
    ("mobile.ios_live_activity", "ios_live_activity"),
    ("mobile.poll_events", "mobile_events_poll"),
    ("mobile.mobile_events_poll", "mobile_events_poll"),
    ("mobile.reply_ai_intent", "ai_intent_reply"),
    ("mobile.ai_intent_reply", "ai_intent_reply"),
    ("mobile.external_intent", "external_intent"),
    ("mobile.media_ocr", "media_ocr"),
    ("mobile.calendar_query", "calendar_query"),
    ("mobile.calendar_create", "calendar_create"),
    ("mobile.contacts_create", "contacts_create"),
    ("mobile.contacts_search", "contacts_search"),
    ("mobile.device_location", "device_location"),
    ("mobile.health_summary", "health_summary"),
];

/// Resolves virtual `__mobile_*` helper function names to `(target_tool_name, implicit_mode)`.
#[must_use]
pub fn resolve_mobile_python_helper(fn_name: &str) -> Option<(&'static str, &'static str)> {
    match fn_name {
        "__mobile_start_activity" => Some((TOOL_NAME_ANDROID_INTENT, "start_activity")),
        "__mobile_start_activity_for_result" => {
            Some((TOOL_NAME_ANDROID_INTENT, "start_activity_for_result"))
        }
        "__mobile_send_broadcast" => Some((TOOL_NAME_ANDROID_INTENT, "send_broadcast")),
        "__mobile_query_handlers" => Some((TOOL_NAME_ANDROID_INTENT, "query_handlers")),
        _ => None,
    }
}

/// Android-only `#[llm_tool]` (`android_intent`) for dispatching Android Intents.
///
/// Supports launching Activities (`StartActivity`, `StartActivityForResult` with `int_*` response capture),
/// sending Broadcasts, and querying `PackageManager` handlers.
#[derive(Debug, Clone)]
pub struct AndroidIntentTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl AndroidIntentTool {
    /// Model-facing description for `android_intent`.
    pub const DESCRIPTION: &'static str = "Dispatch Android Intent (start_activity, start_activity_for_result, send_broadcast, query_handlers).";

    /// Creates a new [`AndroidIntentTool`] backed by `handle`.
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_android_intent_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for AndroidIntentTool {
    type Params = AndroidIntentArgs;
    const NAME: &'static str = TOOL_NAME_ANDROID_INTENT;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::Mutating;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_android_intent_description())
    }

    async fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> Result<llm_tool::ToolOutput, llm_tool::ToolError> {
        let out = self
            .handle
            .try_dispatch_android_intent(params)
            .await
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))?;
        llm_tool::ToolOutput::json(&out)
    }
}

impl Tool for AndroidIntentTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::android_only()
    }

    fn replayed_provenance(&self, output: &serde_json::Value) -> Option<Provenance> {
        replay_taint_if_flagged(output)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed =
                AndroidIntentArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
                    reason: format!("invalid arguments for {TOOL_NAME_ANDROID_INTENT}: {err}"),
                })?;
            let out = self.handle.try_dispatch_android_intent(parsed).await?;
            serde_json::to_value(out).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_ANDROID_INTENT),
                message: format!("failed serializing android_intent result: {err}"),
            })
        })
    }
}

/// Android-only `#[llm_tool]` (`android_broadcast_subscribe`) for dynamically subscribing to OS/app
/// `BroadcastReceiver` actions (`evt_*` handles in `AgentInbox`).
#[derive(Debug, Clone)]
pub struct AndroidBroadcastSubscribeTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl AndroidBroadcastSubscribeTool {
    /// Model-facing description for `android_broadcast_subscribe`.
    pub const DESCRIPTION: &'static str =
        "Subscribe to Android BroadcastReceiver actions and receive reactive evt_* triggers.";

    /// Creates a new [`AndroidBroadcastSubscribeTool`].
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_android_broadcast_subscribe_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for AndroidBroadcastSubscribeTool {
    type Params = AndroidBroadcastSubscribeArgs;
    const NAME: &'static str = TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(
            crate::prompts::render_tool_android_broadcast_subscribe_description(),
        )
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let res = self.handle.subscribe_broadcast(params);
        std::future::ready(llm_tool::ToolOutput::json(&res))
    }
}

impl Tool for AndroidBroadcastSubscribeTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::android_only()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed = AndroidBroadcastSubscribeArgs::deserialize(args).map_err(|err| {
            ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE),
                reason: format!(
                    "invalid arguments for {TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE}: {err}"
                ),
            }
        })?;
        let res = self.handle.subscribe_broadcast(parsed);
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE),
            message: format!("failed serializing android_broadcast_subscribe result: {err}"),
        })
    }
}

/// iOS/macOS `#[llm_tool]` (`ios_shortcut`) for running Apple Shortcuts with `x-callback-url` output capture (`int_*`).
#[derive(Debug, Clone)]
pub struct IosShortcutTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl IosShortcutTool {
    /// Model-facing description for `ios_shortcut`.
    pub const DESCRIPTION: &'static str =
        "Run an Apple Shortcut by name with typed input and capture x-callback-url output.";

    /// Creates a new [`IosShortcutTool`].
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_ios_shortcut_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for IosShortcutTool {
    type Params = IosShortcutArgs;
    const NAME: &'static str = TOOL_NAME_IOS_SHORTCUT;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::Mutating;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_ios_shortcut_description())
    }

    async fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> Result<llm_tool::ToolOutput, llm_tool::ToolError> {
        let res = self.handle.dispatch_ios_shortcut(params).await;
        llm_tool::ToolOutput::json(&res)
    }
}

impl Tool for IosShortcutTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::ios_or_macos()
    }

    fn replayed_provenance(&self, output: &serde_json::Value) -> Option<Provenance> {
        replay_taint_if_flagged(output)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed =
                IosShortcutArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: ToolName::new(TOOL_NAME_IOS_SHORTCUT),
                    reason: format!("invalid arguments for {TOOL_NAME_IOS_SHORTCUT}: {err}"),
                })?;
            let res = self.handle.dispatch_ios_shortcut(parsed).await;
            serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_IOS_SHORTCUT),
                message: format!("failed serializing ios_shortcut result: {err}"),
            })
        })
    }
}

/// iOS-only `#[llm_tool]` (`ios_live_activity`) for starting/updating Lock Screen & Dynamic Island Live Activities (`ActivityKit`).
#[derive(Debug, Clone)]
pub struct IosLiveActivityTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl IosLiveActivityTool {
    /// Model-facing description for `ios_live_activity`.
    pub const DESCRIPTION: &'static str =
        "Start, update, or end an iOS Lock Screen and Dynamic Island Live Activity.";

    /// Creates a new [`IosLiveActivityTool`].
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_ios_live_activity_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for IosLiveActivityTool {
    type Params = IosLiveActivityArgs;
    const NAME: &'static str = TOOL_NAME_IOS_LIVE_ACTIVITY;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_ios_live_activity_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let res = self.handle.update_live_activity(params);
        std::future::ready(llm_tool::ToolOutput::json(&res))
    }
}

impl Tool for IosLiveActivityTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::ios_only()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            IosLiveActivityArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_IOS_LIVE_ACTIVITY),
                reason: format!("invalid arguments for {TOOL_NAME_IOS_LIVE_ACTIVITY}: {err}"),
            })?;
        let res = self.handle.update_live_activity(parsed);
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_IOS_LIVE_ACTIVITY),
            message: format!("failed serializing ios_live_activity result: {err}"),
        })
    }
}

/// Cross-platform `#[llm_tool]` (`ai_intent_reply`) for completing an inbound `AiIntentEnvelope`.
///
/// Handles `ACTION_PROCESS_TEXT`, Share Sheet, `AppIntent`, or Tasker/Shortcuts webhooks and returns the result to the calling app.
#[derive(Debug, Clone)]
pub struct AiIntentReplyTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl AiIntentReplyTool {
    /// Model-facing description for `ai_intent_reply`.
    pub const DESCRIPTION: &'static str = "Reply to an inbound OS AI Intent (ACTION_PROCESS_TEXT, Share Sheet, AppIntent) with replacement text or extras.";

    /// Creates a new [`AiIntentReplyTool`].
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_ai_intent_reply_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for AiIntentReplyTool {
    type Params = AiIntentReplyArgs;
    const NAME: &'static str = TOOL_NAME_AI_INTENT_REPLY;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::Mutating;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_ai_intent_reply_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let out = self
            .handle
            .reply_ai_intent(params)
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))
            .and_then(|res| llm_tool::ToolOutput::json(&res));
        std::future::ready(out)
    }
}

impl Tool for AiIntentReplyTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::host_device_bridge()
    }

    fn replayed_provenance(&self, output: &serde_json::Value) -> Option<Provenance> {
        replay_taint_if_flagged(output)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            AiIntentReplyArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_AI_INTENT_REPLY),
                reason: format!("invalid arguments for {TOOL_NAME_AI_INTENT_REPLY}: {err}"),
            })?;
        let res = self.handle.reply_ai_intent(parsed)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_AI_INTENT_REPLY),
            message: format!("failed serializing ai_intent_reply result: {err}"),
        })
    }
}

/// Cross-platform `#[llm_tool]` (`mobile_events_poll`) for draining buffered `BroadcastReceiver` events (`evt_*`)
/// and inspecting active inbound `AiIntentEnvelope` requests (`int_*`).
#[derive(Debug, Clone)]
pub struct MobileEventsPollTool {
    spec: ToolSpec,
    handle: MobileIntentRuntimeHandle,
}

impl MobileEventsPollTool {
    /// Model-facing description for `mobile_events_poll`.
    pub const DESCRIPTION: &'static str =
        "Poll buffered OS broadcast events (evt_*) and active inbound AI intents (int_*).";

    /// Creates a new [`MobileEventsPollTool`].
    #[must_use]
    pub fn new(handle: MobileIntentRuntimeHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_mobile_events_poll_description(),
        );
        Self { spec, handle }
    }

    /// Returns a reference to the shared [`MobileIntentRuntimeHandle`].
    #[must_use]
    pub const fn handle(&self) -> &MobileIntentRuntimeHandle {
        &self.handle
    }
}

impl llm_tool::RustTool for MobileEventsPollTool {
    type Params = MobileEventsPollArgs;
    const NAME: &'static str = TOOL_NAME_MOBILE_EVENTS_POLL;
    const DESCRIPTION: &'static str = Self::DESCRIPTION;
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_mobile_events_poll_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let res = self.handle.poll_events(&params);
        std::future::ready(llm_tool::ToolOutput::json(&res))
    }
}

impl Tool for MobileEventsPollTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn required_capabilities(&self) -> CapabilitySet {
        CapabilitySet::host_device_bridge()
    }

    fn replayed_provenance(&self, output: &serde_json::Value) -> Option<Provenance> {
        replay_taint_if_flagged(output)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed =
            MobileEventsPollArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_MOBILE_EVENTS_POLL),
                reason: format!("invalid arguments for {TOOL_NAME_MOBILE_EVENTS_POLL}: {err}"),
            })?;
        let res = self.handle.poll_events(&parsed);
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: ToolName::new(TOOL_NAME_MOBILE_EVENTS_POLL),
            message: format!("failed serializing mobile_events_poll result: {err}"),
        })
    }
}
