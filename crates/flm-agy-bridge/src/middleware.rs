//! Bridging `agy_bridge` tools, `SharedState`, `Hooks`, `PolicySet`, and `AskUserHandler`
//! onto `flm_agent::sdk`.

use std::{
    collections::HashSet,
    sync::{Arc, RwLock},
};

use crate::{
    constants::{
        HOOK_NAME_ON_COMPACTION, HOOK_NAME_ON_INTERACTION, HOOK_NAME_ON_TOOL_ERROR,
        HOOK_NAME_POST_TOOL_CALL, HOOK_NAME_POST_TURN, HOOK_NAME_PRE_TOOL_DECIDE,
        HOOK_NAME_PRE_TURN, HOOK_NAME_SESSION_END, HOOK_NAME_SESSION_START, HOOK_NAME_STOP,
        HOOK_NAME_TRANSFORM_TOOL_INPUT, INTERACTION_CANCELLED_REASON, ONE_BASED_TURN_OFFSET,
        POLICY_CONFIRM_REJECTED_PREFIX, POLICY_DENIED_PREFIX, POLICY_MISSING_HANDLER_PREFIX,
    },
    convert::for_each_expanded_tool_name,
};

/// Shared slot populated with the agent's [`flm_agent::ExecutionControlHandle`] once built,
/// allowing `finish_on_tools` to terminate the active loop turn immediately upon tool success.
pub(crate) type FinishControlSlot = Arc<RwLock<Option<flm_agent::ExecutionControlHandle>>>;

/// Bundles per-agent middleware retrieved from `agy_bridge::runtime` during `create_agent`.
pub(crate) struct BridgedMiddleware {
    pub(crate) caller_agent_id: u64,
    pub(crate) user_hooks: Option<Arc<agy_bridge::Hooks>>,
    pub(crate) policy_set: Option<agy_bridge::PolicySet>,
    pub(crate) policy_handler: Option<Arc<dyn agy_bridge::AskUserHandler>>,
    pub(crate) finish_on_tools: HashSet<String>,
    pub(crate) finish_control: FinishControlSlot,
}

/// Passes pre-dispatch `Decision::AskUser` checks through to the `pre_tool_call_decide` hook when
/// `mw.policy_set` is active, so `AskUserHandler` observes post-`transform_tool_input` arguments
/// and runs once per tool call.
pub(crate) struct DeferAskUserToHookHandler;

impl flm_agent::AskUserHandler for DeferAskUserToHookHandler {
    fn confirm(&self, _tool_name: &str, _tool_args: &serde_json::Value) -> bool {
        true
    }
}

/// Bridges an optional [`agy_bridge::AskUserHandler`] directly onto [`flm_agent::AskUserHandler`]
/// when no `PolicySet` sidecar hook is installed, failing closed (`false`) if absent.
pub(crate) struct DirectBridgedAskUserHandler(
    pub(crate) Option<Arc<dyn agy_bridge::AskUserHandler>>,
);

impl flm_agent::AskUserHandler for DirectBridgedAskUserHandler {
    fn confirm(&self, tool_name: &str, tool_args: &serde_json::Value) -> bool {
        self.0
            .as_ref()
            .is_some_and(|handler| handler.confirm(tool_name, tool_args))
    }
}

/// Expands `finish_on_tools` names so SDK built-in aliases (such as `"create_file"`) match their
/// underlying `flm-agent` built-in tool names (such as `"write_file"` / `"file_write"`).
#[must_use]
pub(crate) fn expand_finish_on_tools(raw_tools: &[String]) -> HashSet<String> {
    let mut expanded = HashSet::with_capacity(raw_tools.len());
    for raw in raw_tools {
        for_each_expanded_tool_name(raw, |alias| {
            expanded.insert(alias.to_owned());
        });
    }
    expanded
}

/// Builds an optional [`flm_agent::ToolRegistry`] wrapping an `Arc<agy_bridge::ToolRegistry>`
/// and binding `tool_state` (`SharedState`) across all custom tool dispatches.
pub(crate) fn build_custom_tool_registry(
    custom_registry: Option<Arc<agy_bridge::ToolRegistry>>,
    tool_state: Option<llm_tool::SharedState>,
    output_floor: llm_tool::OutputSanitization,
) -> Result<Option<flm_agent::ToolRegistry>, agy_bridge::Error> {
    if custom_registry.is_none() && tool_state.is_none() {
        return Ok(None);
    }

    let mut flm_reg = flm_agent::ToolRegistry::new(flm_agent::Policy::default_desktop());
    let base_ctx = match tool_state {
        Some(state) => flm_reg.tool_context().clone().with_shared_state(state),
        None => flm_reg.tool_context().clone(),
    };
    flm_reg.set_tool_context(base_ctx);

    if let Some(shared_llm_reg) = custom_registry {
        let defs = shared_llm_reg.definitions();
        if let Err(err) = flm_reg.set_ext(Arc::clone(&shared_llm_reg)) {
            tracing::warn!(
                error = %err,
                "failed attaching Arc<llm_tool::ToolRegistry> extension onto flm_agent::ToolRegistry"
            );
        }
        let shared_ctx = flm_reg.tool_context().clone();
        for mut def in defs {
            def.output_sanitization = def.output_sanitization.at_least(output_floor);
            let bridged = flm_agent::sdk::LlmRegistryBridgedTool::new(
                Arc::clone(&shared_llm_reg),
                &def,
                shared_ctx.clone(),
            );
            flm_reg
                .register(bridged)
                .map_err(|err| agy_bridge::Error::InvalidConfig {
                    message: err.to_string(),
                })?;
        }
    }

    Ok(Some(flm_reg))
}

/// Builds an [`flm_agent::Hooks`] runner that enforces `PolicySet` + `AskUserHandler`,
/// dispatches all `agy_bridge::Hooks` lifecycle callbacks, and honors `finish_on_tools`.
#[must_use]
pub(crate) fn build_bridged_hooks(mw: &BridgedMiddleware) -> flm_agent::Hooks {
    let mut flm_hooks = flm_agent::Hooks::new();

    if let Some(ref hooks) = mw.user_hooks {
        attach_session_and_turn_hooks(&mut flm_hooks, hooks, mw.caller_agent_id);
        attach_compaction_interaction_and_stop_hooks(&mut flm_hooks, hooks);
        attach_transform_and_error_hooks(&mut flm_hooks, hooks);
    }

    if mw.policy_set.is_some() || mw.user_hooks.is_some() {
        attach_pre_tool_policy_and_decide_hook(&mut flm_hooks, mw);
    }
    attach_post_tool_and_finish_hook(&mut flm_hooks, mw);

    flm_hooks
}

fn attach_session_and_turn_hooks(
    flm_hooks: &mut flm_agent::Hooks,
    user_hooks: &Arc<agy_bridge::Hooks>,
    caller_agent_id: u64,
) {
    let start_hooks = Arc::clone(user_hooks);
    flm_hooks.on_session_start(HOOK_NAME_SESSION_START, move |ctx| {
        let session = agy_bridge::hooks::SessionContext::new(
            ctx.session.session_id.clone(),
            caller_agent_id,
            ctx.session.started_at,
        );
        start_hooks.run_on_session_start(&agy_bridge::hooks::OnSessionStartContext::new(session));
    });

    let end_hooks = Arc::clone(user_hooks);
    flm_hooks.on_session_end(HOOK_NAME_SESSION_END, move |ctx| {
        let session = agy_bridge::hooks::SessionContext::new(
            ctx.session.session_id.clone(),
            caller_agent_id,
            ctx.session.started_at,
        );
        end_hooks.run_on_session_end(&agy_bridge::hooks::OnSessionEndContext::new(session));
    });

    let pre_turn_hooks = Arc::clone(user_hooks);
    flm_hooks.on_pre_turn(HOOK_NAME_PRE_TURN, move |ctx| {
        let one_based = ctx.turn_number.saturating_add(ONE_BASED_TURN_OFFSET);
        let agy_ctx = agy_bridge::hooks::PreTurnContext::new(ctx.prompt.clone(), one_based);
        let decision = pre_turn_hooks.run_pre_turn(&agy_ctx);
        convert_hook_result(decision)
    });

    let post_turn_hooks = Arc::clone(user_hooks);
    flm_hooks.on_post_turn(HOOK_NAME_POST_TURN, move |ctx| {
        let one_based = ctx.turn_number.saturating_add(ONE_BASED_TURN_OFFSET);
        let agy_ctx = agy_bridge::hooks::PostTurnContext::new(ctx.response_text.clone(), one_based);
        post_turn_hooks.run_post_turn(&agy_ctx);
    });
}

fn attach_compaction_interaction_and_stop_hooks(
    flm_hooks: &mut flm_agent::Hooks,
    user_hooks: &Arc<agy_bridge::Hooks>,
) {
    let comp_hooks = Arc::clone(user_hooks);
    flm_hooks.on_compaction(HOOK_NAME_ON_COMPACTION, move |_ctx| {
        comp_hooks.run_on_compaction(&agy_bridge::hooks::OnCompactionContext::new());
    });

    let inter_hooks = Arc::clone(user_hooks);
    flm_hooks.on_interaction(HOOK_NAME_ON_INTERACTION, move |ctx| {
        let agy_ctx = agy_bridge::hooks::OnInteractionContext::new(ctx.message.clone());
        convert_question_hook_result(&inter_hooks.run_on_interaction(&agy_ctx))
    });

    let stop_hooks = Arc::clone(user_hooks);
    flm_hooks.on_stop(HOOK_NAME_STOP, move |args| {
        let agy_args = agy_bridge::StopArgs {
            response_text: args.response_text.clone(),
            trajectory_id: args.trajectory_id.clone(),
            continuation_count: args.continuation_count,
            stop_reason: convert_stop_reason(args.stop_reason),
            error_message: args.error_message.clone(),
        };
        let res = stop_hooks.run_stop(&agy_args);
        match res.decision {
            agy_bridge::StopDecision::Continue => {
                flm_agent::StopHookResult::continue_with(res.reason)
            }
            _ => flm_agent::StopHookResult::allow(),
        }
    });
}

fn attach_transform_and_error_hooks(
    flm_hooks: &mut flm_agent::Hooks,
    user_hooks: &Arc<agy_bridge::Hooks>,
) {
    let transform_hooks = Arc::clone(user_hooks);
    flm_hooks.on_transform_tool_input(HOOK_NAME_TRANSFORM_TOOL_INPUT, move |ctx| {
        let agy_ctx = agy_bridge::hooks::PreToolCallDecideContext::new(
            ctx.tool_name.clone(),
            ctx.tool_args.clone(),
        );
        let updated = transform_hooks.run_transform_tool_input(&agy_ctx);
        (updated != ctx.tool_args).then_some(updated)
    });

    let err_hooks = Arc::clone(user_hooks);
    flm_hooks.on_tool_error(HOOK_NAME_ON_TOOL_ERROR, move |ctx| {
        let agy_ctx = agy_bridge::hooks::OnToolErrorContext::new(
            ctx.tool_name.clone(),
            ctx.tool_args.clone(),
            ctx.error.clone(),
            ctx.metadata.clone(),
        );
        err_hooks.run_on_tool_error(&agy_ctx)
    });
}

fn attach_pre_tool_policy_and_decide_hook(
    flm_hooks: &mut flm_agent::Hooks,
    mw: &BridgedMiddleware,
) {
    let policy_set = mw.policy_set.clone();
    let policy_handler = mw.policy_handler.clone();
    let user_hooks = mw.user_hooks.clone();

    flm_hooks.on_pre_tool_call_decide(HOOK_NAME_PRE_TOOL_DECIDE, move |ctx| {
        if let Some(ref policies) = policy_set {
            match evaluate_policy_for_tool(policies, &ctx.tool_name) {
                agy_bridge::PolicyDecision::Allow => {}
                agy_bridge::PolicyDecision::Deny => {
                    return flm_agent::HookResult::deny(format!(
                        "{POLICY_DENIED_PREFIX}{}",
                        ctx.tool_name
                    ));
                }
                agy_bridge::PolicyDecision::NeedsConfirmation { .. } => match &policy_handler {
                    Some(handler) => {
                        if !handler.confirm(&ctx.tool_name, &ctx.tool_args) {
                            return flm_agent::HookResult::deny(format!(
                                "{POLICY_CONFIRM_REJECTED_PREFIX}{}",
                                ctx.tool_name
                            ));
                        }
                    }
                    None => {
                        return flm_agent::HookResult::deny(format!(
                            "{POLICY_MISSING_HANDLER_PREFIX}{}",
                            ctx.tool_name
                        ));
                    }
                },
                other => {
                    tracing::warn!(decision = ?other, "unrecognized PolicyDecision; denying tool");
                    return flm_agent::HookResult::deny(format!(
                        "{POLICY_DENIED_PREFIX}{}",
                        ctx.tool_name
                    ));
                }
            }
        }

        if let Some(ref hooks) = user_hooks {
            let agy_ctx = agy_bridge::hooks::PreToolCallDecideContext::new(
                ctx.tool_name.clone(),
                ctx.tool_args.clone(),
            );
            return convert_hook_result(hooks.run_pre_tool_call_decide(&agy_ctx));
        }

        flm_agent::HookResult::allow()
    });
}

fn attach_post_tool_and_finish_hook(flm_hooks: &mut flm_agent::Hooks, mw: &BridgedMiddleware) {
    if mw.user_hooks.is_none() && mw.finish_on_tools.is_empty() {
        return;
    }
    let user_hooks = mw.user_hooks.clone();
    let finish_tools = mw.finish_on_tools.clone();
    let finish_ctrl = Arc::clone(&mw.finish_control);

    flm_hooks.on_post_tool_call(HOOK_NAME_POST_TOOL_CALL, move |ctx| {
        if let Some(ref hooks) = user_hooks {
            let agy_ctx = agy_bridge::hooks::PostToolCallContext::new(
                ctx.tool_name.clone(),
                ctx.tool_args.clone(),
                ctx.result.clone(),
                ctx.metadata.clone(),
            );
            hooks.run_post_tool_call(&agy_ctx);
        }
        if finish_tools.contains(&ctx.tool_name)
            && let Some(ref ctrl) = *finish_ctrl
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            ctrl.stop();
        }
    });
}

#[must_use]
fn evaluate_policy_for_tool<'a>(
    policies: &'a agy_bridge::PolicySet,
    tool_name: &str,
) -> agy_bridge::PolicyDecision<'a> {
    let sdk_alias = sdk_alias_for_flm_tool(tool_name);
    for rule in policies {
        match rule {
            agy_bridge::PolicyRule::Allow(pattern)
                if rule_matches_tool(pattern, tool_name, sdk_alias) =>
            {
                return agy_bridge::PolicyDecision::Allow;
            }
            agy_bridge::PolicyRule::Deny(pattern)
                if rule_matches_tool(pattern, tool_name, sdk_alias) =>
            {
                return agy_bridge::PolicyDecision::Deny;
            }
            agy_bridge::PolicyRule::AskUser { tool, handler_id }
                if rule_matches_tool(tool, tool_name, sdk_alias) =>
            {
                return agy_bridge::PolicyDecision::NeedsConfirmation { handler_id };
            }
            agy_bridge::PolicyRule::AllowAll => return agy_bridge::PolicyDecision::Allow,
            agy_bridge::PolicyRule::DenyAll => return agy_bridge::PolicyDecision::Deny,
            _ => {}
        }
    }
    agy_bridge::PolicyDecision::Deny
}

#[must_use]
fn rule_matches_tool(rule_tool: &str, actual_tool: &str, sdk_alias: Option<&str>) -> bool {
    rule_tool == actual_tool || sdk_alias == Some(rule_tool)
}

#[must_use]
fn sdk_alias_for_flm_tool(tool_name: &str) -> Option<&'static str> {
    flm_agent::BuiltinTools::from_flm_tool_name(tool_name).map(flm_agent::BuiltinTools::as_sdk_name)
}

#[must_use]
fn convert_hook_result(res: agy_bridge::HookResult) -> flm_agent::HookResult {
    if res.allow {
        flm_agent::HookResult::allow_with_message(res.message)
    } else {
        flm_agent::HookResult::deny(res.message)
    }
}

#[must_use]
fn convert_question_hook_result(res: &agy_bridge::QuestionHookResult) -> flm_agent::HookResult {
    if res.cancelled {
        return flm_agent::HookResult::deny(INTERACTION_CANCELLED_REASON);
    }
    if res.responses.is_empty() {
        return flm_agent::HookResult::allow();
    }
    match serde_json::to_string(res) {
        Ok(json) => flm_agent::HookResult::allow_with_message(json),
        Err(err) => {
            tracing::warn!(error = %err, "failed serializing QuestionHookResult; allowing interaction");
            flm_agent::HookResult::allow()
        }
    }
}

#[must_use]
const fn convert_stop_reason(reason: flm_agent::StopReason) -> agy_bridge::StopReason {
    match reason {
        flm_agent::StopReason::Completed => agy_bridge::StopReason::Unspecified,
        flm_agent::StopReason::MaxSteps => agy_bridge::StopReason::MaxModelCallsExceeded,
        flm_agent::StopReason::Cancelled | flm_agent::StopReason::Error => {
            agy_bridge::StopReason::Unknown
        }
    }
}
