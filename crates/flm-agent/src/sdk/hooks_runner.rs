//! Lifecycle hook callback definitions and `Hooks` runner (`flm_agent::sdk::hooks_runner`).

use std::{fmt, sync::Arc};

use super::middleware::{
    HookEntry, HookPoint, HookResult, OnCompactionContext, OnInteractionContext,
    OnSessionEndContext, OnSessionStartContext, OnToolErrorContext, PostToolCallContext,
    PostTurnContext, PreToolCallDecideContext, PreTurnContext, StopArgs, StopDecision,
    StopHookResult,
};

type BoxPreTurnFn = Box<dyn Fn(&PreTurnContext) -> HookResult + Send + Sync>;
type BoxPostTurnFn = Box<dyn Fn(&PostTurnContext) + Send + Sync>;
type BoxPreToolDecideFn = Box<dyn Fn(&PreToolCallDecideContext) -> HookResult + Send + Sync>;
type BoxPostToolCallFn = Box<dyn Fn(&PostToolCallContext) + Send + Sync>;
type BoxOnToolErrorFn = Box<dyn Fn(&OnToolErrorContext) -> Option<String> + Send + Sync>;
type BoxOnSessionStartFn = Box<dyn Fn(&OnSessionStartContext) + Send + Sync>;
type BoxOnSessionEndFn = Box<dyn Fn(&OnSessionEndContext) + Send + Sync>;
type BoxOnCompactionFn = Box<dyn Fn(&OnCompactionContext) + Send + Sync>;
type BoxOnInteractionFn = Box<dyn Fn(&OnInteractionContext) -> HookResult + Send + Sync>;
type BoxStopFn = Box<dyn Fn(&StopArgs) -> StopHookResult + Send + Sync>;
type BoxTransformInputFn =
    Box<dyn Fn(&PreToolCallDecideContext) -> Option<serde_json::Value> + Send + Sync>;

/// Callback variants accepted by [`Hooks::register`] (`agy-bridge` `HookCallback` 1-to-1 drop-in compatible).
///
/// Accepts `Box::new(...)` closures directly (matching `agy-bridge` and `ghidra_re`).
pub enum HookCallback {
    /// Invoked before each turn; can allow or deny the turn.
    PreTurn(BoxPreTurnFn),
    /// Invoked after each turn completes.
    PostTurn(BoxPostTurnFn),
    /// Invoked before a tool call executes; can allow or deny the call.
    PreToolCallDecide(BoxPreToolDecideFn),
    /// Invoked after a tool call succeeds.
    PostToolCall(BoxPostToolCallFn),
    /// Invoked when a tool call fails; may return `Some(replacement)` to recover.
    OnToolError(BoxOnToolErrorFn),
    /// Invoked when a new agent session begins.
    OnSessionStart(BoxOnSessionStartFn),
    /// Invoked when an agent session ends.
    OnSessionEnd(BoxOnSessionEndFn),
    /// Invoked when conversation history is compacted.
    OnCompaction(BoxOnCompactionFn),
    /// Invoked on each user interaction.
    OnInteraction(BoxOnInteractionFn),
    /// Invoked when a turn completes to decide whether to stop or continue.
    Stop(BoxStopFn),
    /// Transforms tool input arguments before execution.
    TransformToolInput(BoxTransformInputFn),
}

impl HookCallback {
    /// Returns the [`HookPoint`] associated with this callback.
    #[must_use]
    pub const fn hook_point(&self) -> HookPoint {
        match self {
            Self::PreTurn(_) => HookPoint::PreTurn,
            Self::PostTurn(_) => HookPoint::PostTurn,
            Self::PreToolCallDecide(_) | Self::TransformToolInput(_) => {
                HookPoint::PreToolCallDecide
            }
            Self::PostToolCall(_) => HookPoint::PostToolCall,
            Self::OnToolError(_) => HookPoint::OnToolError,
            Self::OnSessionStart(_) => HookPoint::OnSessionStart,
            Self::OnSessionEnd(_) => HookPoint::OnSessionEnd,
            Self::OnCompaction(_) => HookPoint::OnCompaction,
            Self::OnInteraction(_) => HookPoint::OnInteraction,
            Self::Stop(_) => HookPoint::Stop,
        }
    }
}

impl fmt::Debug for HookCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HookCallback::{}", self.hook_point().label())
    }
}

type SharedPreTurnFn = Arc<dyn Fn(&PreTurnContext) -> HookResult + Send + Sync>;
type SharedPostTurnFn = Arc<dyn Fn(&PostTurnContext) + Send + Sync>;
type SharedPreToolDecideFn = Arc<dyn Fn(&PreToolCallDecideContext) -> HookResult + Send + Sync>;
type SharedPostToolCallFn = Arc<dyn Fn(&PostToolCallContext) + Send + Sync>;
type SharedOnToolErrorFn = Arc<dyn Fn(&OnToolErrorContext) -> Option<String> + Send + Sync>;
type SharedOnSessionStartFn = Arc<dyn Fn(&OnSessionStartContext) + Send + Sync>;
type SharedOnSessionEndFn = Arc<dyn Fn(&OnSessionEndContext) + Send + Sync>;
type SharedOnCompactionFn = Arc<dyn Fn(&OnCompactionContext) + Send + Sync>;
type SharedOnInteractionFn = Arc<dyn Fn(&OnInteractionContext) -> HookResult + Send + Sync>;
type SharedStopFn = Arc<dyn Fn(&StopArgs) -> StopHookResult + Send + Sync>;
type SharedTransformInputFn =
    Arc<dyn Fn(&PreToolCallDecideContext) -> Option<serde_json::Value> + Send + Sync>;

#[derive(Clone)]
enum SharedHookCallback {
    PreTurn(SharedPreTurnFn),
    PostTurn(SharedPostTurnFn),
    PreToolCallDecide(SharedPreToolDecideFn),
    PostToolCall(SharedPostToolCallFn),
    OnToolError(SharedOnToolErrorFn),
    OnSessionStart(SharedOnSessionStartFn),
    OnSessionEnd(SharedOnSessionEndFn),
    OnCompaction(SharedOnCompactionFn),
    OnInteraction(SharedOnInteractionFn),
    Stop(SharedStopFn),
    TransformToolInput(SharedTransformInputFn),
}

impl From<HookCallback> for SharedHookCallback {
    fn from(cb: HookCallback) -> Self {
        match cb {
            HookCallback::PreTurn(f) => Self::PreTurn(Arc::from(f)),
            HookCallback::PostTurn(f) => Self::PostTurn(Arc::from(f)),
            HookCallback::PreToolCallDecide(f) => Self::PreToolCallDecide(Arc::from(f)),
            HookCallback::PostToolCall(f) => Self::PostToolCall(Arc::from(f)),
            HookCallback::OnToolError(f) => Self::OnToolError(Arc::from(f)),
            HookCallback::OnSessionStart(f) => Self::OnSessionStart(Arc::from(f)),
            HookCallback::OnSessionEnd(f) => Self::OnSessionEnd(Arc::from(f)),
            HookCallback::OnCompaction(f) => Self::OnCompaction(Arc::from(f)),
            HookCallback::OnInteraction(f) => Self::OnInteraction(Arc::from(f)),
            HookCallback::Stop(f) => Self::Stop(Arc::from(f)),
            HookCallback::TransformToolInput(f) => Self::TransformToolInput(Arc::from(f)),
        }
    }
}

/// Middleware hook runner supporting all `agy-bridge` lifecycle points.
#[derive(Clone, Default)]
pub struct Hooks {
    callbacks: Vec<(HookPoint, String, SharedHookCallback)>,
}

impl fmt::Debug for Hooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hooks")
            .field("callbacks_count", &self.callbacks.len())
            .finish()
    }
}

impl Hooks {
    /// Creates an empty `Hooks` runner.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            callbacks: Vec::new(),
        }
    }

    /// Registers a named [`HookCallback`], replacing any existing callback with the same name and [`HookPoint`].
    pub fn register(&mut self, name: impl Into<String>, callback: HookCallback) -> &mut Self {
        let point = callback.hook_point();
        let name_str = name.into();
        let shared = SharedHookCallback::from(callback);
        if let Some(slot) = self
            .callbacks
            .iter_mut()
            .find(|(p, n, _)| *p == point && *n == name_str)
        {
            *slot = (point, name_str, shared);
        } else {
            self.callbacks.push((point, name_str, shared));
        }
        self
    }

    /// Registers a [`HookPoint::PreTurn`] callback (`&mut self`).
    pub fn on_pre_turn(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&PreTurnContext) -> HookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::PreTurn(Box::new(f)))
    }

    /// Registers a [`HookPoint::PostTurn`] callback (`&mut self`).
    pub fn on_post_turn(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&PostTurnContext) + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::PostTurn(Box::new(f)))
    }

    /// Registers a [`HookPoint::PreToolCallDecide`] callback (`&mut self`).
    pub fn on_pre_tool_call_decide(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&PreToolCallDecideContext) -> HookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::PreToolCallDecide(Box::new(f)))
    }

    /// Registers a [`HookPoint::PostToolCall`] callback (`&mut self`).
    pub fn on_post_tool_call(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&PostToolCallContext) + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::PostToolCall(Box::new(f)))
    }

    /// Registers a [`HookPoint::OnToolError`] callback (`&mut self`).
    pub fn on_tool_error(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&OnToolErrorContext) -> Option<String> + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::OnToolError(Box::new(f)))
    }

    /// Registers a [`HookPoint::OnCompaction`] callback (`&mut self`).
    pub fn on_compaction(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&OnCompactionContext) + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::OnCompaction(Box::new(f)))
    }

    /// Registers a [`HookPoint::OnInteraction`] callback (`&mut self`).
    pub fn on_interaction(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&OnInteractionContext) -> HookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::OnInteraction(Box::new(f)))
    }

    /// Registers a [`HookPoint::OnSessionStart`] callback (`&mut self`).
    pub fn on_session_start(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&OnSessionStartContext) + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::OnSessionStart(Box::new(f)))
    }

    /// Registers a [`HookPoint::OnSessionEnd`] callback (`&mut self`).
    pub fn on_session_end(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&OnSessionEndContext) + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::OnSessionEnd(Box::new(f)))
    }

    /// Registers a [`HookPoint::Stop`] callback (`&mut self`).
    pub fn on_stop(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&StopArgs) -> StopHookResult + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::Stop(Box::new(f)))
    }

    /// Registers a [`HookCallback::TransformToolInput`] callback (`&mut self`).
    pub fn on_transform_tool_input(
        &mut self,
        name: impl Into<String>,
        f: impl Fn(&PreToolCallDecideContext) -> Option<serde_json::Value> + Send + Sync + 'static,
    ) -> &mut Self {
        self.register(name, HookCallback::TransformToolInput(Box::new(f)))
    }

    /// Fluent builder registering a [`HookPoint::PreTurn`] callback.
    #[must_use]
    pub fn with_pre_turn(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&PreTurnContext) -> HookResult + Send + Sync + 'static,
    ) -> Self {
        self.on_pre_turn(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::PostTurn`] callback.
    #[must_use]
    pub fn with_post_turn(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&PostTurnContext) + Send + Sync + 'static,
    ) -> Self {
        self.on_post_turn(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::PreToolCallDecide`] callback.
    #[must_use]
    pub fn with_pre_tool_call_decide(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&PreToolCallDecideContext) -> HookResult + Send + Sync + 'static,
    ) -> Self {
        self.on_pre_tool_call_decide(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::PostToolCall`] callback.
    #[must_use]
    pub fn with_post_tool_call(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&PostToolCallContext) + Send + Sync + 'static,
    ) -> Self {
        self.on_post_tool_call(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::OnToolError`] callback.
    #[must_use]
    pub fn with_tool_error(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&OnToolErrorContext) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.on_tool_error(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::OnCompaction`] callback.
    #[must_use]
    pub fn with_compaction(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&OnCompactionContext) + Send + Sync + 'static,
    ) -> Self {
        self.on_compaction(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::OnSessionStart`] callback.
    #[must_use]
    pub fn with_session_start(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&OnSessionStartContext) + Send + Sync + 'static,
    ) -> Self {
        self.on_session_start(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::OnSessionEnd`] callback.
    #[must_use]
    pub fn with_session_end(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&OnSessionEndContext) + Send + Sync + 'static,
    ) -> Self {
        self.on_session_end(name, f);
        self
    }

    /// Fluent builder registering a [`HookPoint::Stop`] callback.
    #[must_use]
    pub fn with_stop(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&StopArgs) -> StopHookResult + Send + Sync + 'static,
    ) -> Self {
        self.on_stop(name, f);
        self
    }

    /// Fluent builder registering a [`HookCallback::TransformToolInput`] callback.
    #[must_use]
    pub fn with_transform_tool_input(
        mut self,
        name: impl Into<String>,
        f: impl Fn(&PreToolCallDecideContext) -> Option<serde_json::Value> + Send + Sync + 'static,
    ) -> Self {
        self.on_transform_tool_input(name, f);
        self
    }

    /// Returns `true` if no callbacks are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.callbacks.is_empty()
    }

    /// Returns the number of registered callbacks.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.callbacks.len()
    }

    /// Returns `true` if at least one [`HookCallback::TransformToolInput`] callback is registered.
    #[must_use]
    pub fn has_transform_tool_input(&self) -> bool {
        self.callbacks
            .iter()
            .any(|(_, _, cb)| matches!(cb, SharedHookCallback::TransformToolInput(_)))
    }

    /// Returns `true` if at least one [`HookCallback::PreToolCallDecide`] callback is registered.
    #[must_use]
    pub fn has_pre_tool_call_decide(&self) -> bool {
        self.callbacks
            .iter()
            .any(|(_, _, cb)| matches!(cb, SharedHookCallback::PreToolCallDecide(_)))
    }

    /// Returns `true` if at least one [`HookCallback::PostToolCall`] callback is registered.
    #[must_use]
    pub fn has_post_tool_call(&self) -> bool {
        self.callbacks
            .iter()
            .any(|(_, _, cb)| matches!(cb, SharedHookCallback::PostToolCall(_)))
    }

    /// Returns `true` if at least one [`HookCallback::OnToolError`] callback is registered.
    #[must_use]
    pub fn has_on_tool_error(&self) -> bool {
        self.callbacks
            .iter()
            .any(|(_, _, cb)| matches!(cb, SharedHookCallback::OnToolError(_)))
    }

    /// Returns `true` if any tool-invocation callback (`TransformToolInput`, `PreToolCallDecide`,
    /// `PostToolCall`, or `OnToolError`) is registered.
    #[must_use]
    pub fn has_tool_callbacks(&self) -> bool {
        self.callbacks.iter().any(|(_, _, cb)| {
            matches!(
                cb,
                SharedHookCallback::TransformToolInput(_)
                    | SharedHookCallback::PreToolCallDecide(_)
                    | SharedHookCallback::PostToolCall(_)
                    | SharedHookCallback::OnToolError(_)
            )
        })
    }

    /// Returns [`HookEntry`] descriptors for all registered callbacks.
    #[must_use]
    pub fn entries(&self) -> Vec<HookEntry> {
        self.callbacks
            .iter()
            .enumerate()
            .map(|(idx, (point, name, _))| HookEntry {
                name: name.clone(),
                point: *point,
                callback_id: format!("cb_{idx}_{name}"),
            })
            .collect()
    }

    /// Runs all [`HookPoint::PreTurn`] callbacks in registration order.
    #[must_use]
    pub fn run_pre_turn(&self, ctx: &PreTurnContext) -> HookResult {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::PreTurn
                && let SharedHookCallback::PreTurn(f) = cb
            {
                let res = f(ctx);
                if !res.allow {
                    return res;
                }
            }
        }
        HookResult::allow()
    }

    /// Runs all [`HookPoint::PostTurn`] callbacks in registration order.
    pub fn run_post_turn(&self, ctx: &PostTurnContext) {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::PostTurn
                && let SharedHookCallback::PostTurn(f) = cb
            {
                f(ctx);
            }
        }
    }

    /// Runs all [`HookCallback::TransformToolInput`] callbacks in registration order.
    #[must_use]
    pub fn run_transform_tool_input(&self, ctx: &PreToolCallDecideContext) -> serde_json::Value {
        let mut args = ctx.tool_args.clone();
        for (_, _, cb) in &self.callbacks {
            if let SharedHookCallback::TransformToolInput(f) = cb {
                let current_ctx =
                    PreToolCallDecideContext::new(ctx.tool_name.clone(), args.clone());
                if let Some(updated) = f(&current_ctx) {
                    args = updated;
                }
            }
        }
        args
    }

    /// Runs all [`HookPoint::PreToolCallDecide`] callbacks in registration order.
    #[must_use]
    pub fn run_pre_tool_call_decide(&self, ctx: &PreToolCallDecideContext) -> HookResult {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::PreToolCallDecide
                && let SharedHookCallback::PreToolCallDecide(f) = cb
            {
                let res = f(ctx);
                if !res.allow {
                    return res;
                }
            }
        }
        HookResult::allow()
    }

    /// Alias for [`Self::run_pre_tool_call_decide`].
    #[must_use]
    pub fn evaluate_pre_tool(&self, ctx: &PreToolCallDecideContext) -> HookResult {
        self.run_pre_tool_call_decide(ctx)
    }

    /// Runs all [`HookPoint::PostToolCall`] callbacks in registration order.
    pub fn run_post_tool_call(&self, ctx: &PostToolCallContext) {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::PostToolCall
                && let SharedHookCallback::PostToolCall(f) = cb
            {
                f(ctx);
            }
        }
    }

    /// Alias for [`Self::run_post_tool_call`].
    pub fn notify_post_tool(&self, ctx: &PostToolCallContext) {
        self.run_post_tool_call(ctx);
    }

    /// Runs all [`HookPoint::OnToolError`] callbacks in registration order, returning the first replacement output.
    #[must_use]
    pub fn run_on_tool_error(&self, ctx: &OnToolErrorContext) -> Option<String> {
        let mut replacement = None;
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::OnToolError
                && let SharedHookCallback::OnToolError(f) = cb
                && let Some(rep) = f(ctx)
                && replacement.is_none()
            {
                replacement = Some(rep);
            }
        }
        replacement
    }

    /// Alias for [`Self::run_on_tool_error`].
    #[must_use]
    pub fn notify_tool_error(&self, ctx: &OnToolErrorContext) -> Option<String> {
        self.run_on_tool_error(ctx)
    }

    /// Runs all [`HookPoint::OnSessionStart`] callbacks in registration order.
    pub fn run_on_session_start(&self, ctx: &OnSessionStartContext) {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::OnSessionStart
                && let SharedHookCallback::OnSessionStart(f) = cb
            {
                f(ctx);
            }
        }
    }

    /// Runs all [`HookPoint::OnSessionEnd`] callbacks in registration order.
    pub fn run_on_session_end(&self, ctx: &OnSessionEndContext) {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::OnSessionEnd
                && let SharedHookCallback::OnSessionEnd(f) = cb
            {
                f(ctx);
            }
        }
    }

    /// Runs all [`HookPoint::OnCompaction`] callbacks in registration order.
    pub fn run_on_compaction(&self, ctx: &OnCompactionContext) {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::OnCompaction
                && let SharedHookCallback::OnCompaction(f) = cb
            {
                f(ctx);
            }
        }
    }

    /// Runs all [`HookPoint::OnInteraction`] callbacks in registration order.
    #[must_use]
    pub fn run_on_interaction(&self, ctx: &OnInteractionContext) -> HookResult {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::OnInteraction
                && let SharedHookCallback::OnInteraction(f) = cb
            {
                let res = f(ctx);
                if !res.allow {
                    return res;
                }
            }
        }
        HookResult::allow()
    }

    /// Runs all [`HookPoint::Stop`] callbacks in registration order.
    #[must_use]
    pub fn run_stop(&self, args: &StopArgs) -> StopHookResult {
        for (p, _, cb) in &self.callbacks {
            if *p == HookPoint::Stop
                && let SharedHookCallback::Stop(f) = cb
            {
                let res = f(args);
                if res.decision == StopDecision::Continue && !res.reason.trim().is_empty() {
                    return res;
                }
            }
        }
        StopHookResult::allow()
    }
}
