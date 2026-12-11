//! Batch tool approval, execution, and message construction helpers for [`AgentLoop`].
//!
//! Approvals for one batch are requested concurrently and each is bounded by the loop's approval
//! timeout ([`APPROVAL_TIMEOUT`] by default); an unanswered approval becomes `PERMISSION_DENIED`
//! with reason [`APPROVAL_TIMEOUT_REASON`] (`docs/agent.md` §7.3, `L164.B.3`).

use std::{sync::Arc, time::Duration};

use super::{
    AgentLoop,
    events::{AgentLoopEvent, Yielded},
    ids::RunIdScope,
};
use crate::{
    config::SessionExecutionMode,
    hardening::{HardenedToolOutput, estimate_expected_idle, execute_batch_hardened},
    message::{ContentPart, Message, MessageMeta, Role},
    parser::ParsedToolCall,
    permission::Permission,
    policy::Decision,
    provenance::{Provenance, TurnTaint},
    tool::ToolError,
    types::{MessageId, ToolName},
};

/// Default bound on how long one approval request may stay unanswered (`docs/agent.md` §7.3).
pub const APPROVAL_TIMEOUT: Duration = Duration::from_mins(2);

/// Denial reason recorded when an approval request expires (`docs/agent.md` §7.3).
pub const APPROVAL_TIMEOUT_REASON: &str = "timeout";

/// Separator marking an MCP-namespaced tool name (`server__tool`).
const MCP_NAMESPACE_SEP: &str = crate::names::MCP_TOOL_SEPARATOR;

/// Sender identifier recorded in `mailbox_hub` for assistant/tool turns.
const DEFAULT_AGENT_MAILBOX_SENDER: &str = "agent";

/// Milliseconds per second used when converting epoch millisecond timestamps.
const MILLIS_PER_SEC: u64 = 1_000;

/// Internal error detail reported when a tool wave call produces no output slot.
const MISSING_OUTPUT_MESSAGE: &str = "tool execution produced no output";

/// Final approval state of one tool call in a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalOutcome {
    /// Allowed by policy, mode, or an approving answer.
    Approved,
    /// Denied by policy, mode, or a denying answer.
    Denied,
    /// The approval request stayed unanswered past the approval timeout.
    TimedOut {
        /// Permission the expired request asked for.
        permission: Permission,
    },
}

impl ApprovalOutcome {
    /// Policy decision handed to the executor; an expired approval never executes.
    #[must_use]
    pub const fn decision(self) -> Decision {
        match self {
            Self::Approved => Decision::Approve,
            Self::Denied | Self::TimedOut { .. } => Decision::Deny,
        }
    }

    #[must_use]
    const fn from_answer(approved: bool) -> Self {
        if approved {
            Self::Approved
        } else {
            Self::Denied
        }
    }
}

/// Error raised when the loop must execute tools but no workspace root is configured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "no workspace context: configure ToolRegistry::set_workspace_context before running tool calls"
)]
pub struct MissingWorkspaceError;

/// Approval still to be requested from the provider during the concurrent phase.
struct PendingApproval<'a> {
    slot: usize,
    call: &'a ParsedToolCall,
    permission: Permission,
}

fn is_tainted_sink_blocked(enforce_taint: bool, tool_name: &str) -> bool {
    if !enforce_taint {
        return false;
    }
    match crate::taint::TurnTaint::UntrustedNetwork.check_sink_allowed(tool_name, None) {
        Ok(()) => false,
        Err(sink_err) => {
            tracing::debug!(
                tool = %tool_name,
                error = %sink_err,
                "tool call blocked by TurnTaint sink gate"
            );
            true
        }
    }
}

struct BatchSubcallEvalState {
    is_yolo: bool,
    perm: Permission,
    batch_network_taint: bool,
    batch_mcp_taint: bool,
}

impl AgentLoop {
    /// Configures how long one approval request may stay unanswered (`L164.B.3`).
    #[must_use]
    pub const fn with_approval_timeout(mut self, timeout: Duration) -> Self {
        self.approval_timeout = timeout;
        self
    }

    /// Returns the configured approval timeout.
    #[must_use]
    pub const fn approval_timeout(&self) -> Duration {
        self.approval_timeout
    }

    fn evaluate_batch_subcalls_decision(
        &self,
        batch_args: &serde_json::Value,
        active_policy: &crate::policy::Policy,
        st: &mut BatchSubcallEvalState,
    ) -> Decision {
        const BATCH_CALLS_KEY: &str = "calls";
        const BATCH_SUBCALL_NAME_KEY: &str = "name";
        const BATCH_SUBCALL_ARGS_KEY: &str = "arguments";

        let mut worst = Decision::Approve;
        let normalized = crate::tools::batch::normalize_batch_args(batch_args);
        let Some(sub_calls) = normalized
            .get(BATCH_CALLS_KEY)
            .and_then(serde_json::Value::as_array)
        else {
            return worst;
        };
        for sub in sub_calls {
            let Some(sub_name_str) = sub
                .get(BATCH_SUBCALL_NAME_KEY)
                .and_then(serde_json::Value::as_str)
            else {
                continue;
            };
            let sub_name = ToolName::new(sub_name_str);
            let sub_declared_perm = self.registry.declared_permission(&sub_name);
            let sub_perm = sub_declared_perm.unwrap_or(Permission::Dangerous);
            if sub_perm > st.perm {
                st.perm = sub_perm;
            }
            let sub_args = sub
                .get(BATCH_SUBCALL_ARGS_KEY)
                .unwrap_or(&serde_json::Value::Null);
            let sub_tainted = st.batch_network_taint || st.batch_mcp_taint;
            let active_taint = sub_tainted && !st.is_yolo;
            let sub_dec = match sub_declared_perm {
                Some(_) if self.mode == SessionExecutionMode::PlanReadOnly => {
                    if crate::hardening::PlanCapabilitySet::READ_ONLY
                        .allows_tool(sub_name_str, sub_perm)
                        || active_policy.are_plan_artifact_args_allowed(sub_name_str, sub_args)
                    {
                        Decision::Approve
                    } else {
                        Decision::Deny
                    }
                }
                Some(_) => {
                    let sink_blocked = is_tainted_sink_blocked(active_taint, sub_name_str);
                    let headless_blocked = !self.has_custom_approval_provider
                        && active_taint
                        && (sink_blocked
                            || !crate::taint::TurnTaint::UntrustedNetwork
                                .is_headless_tool_call_with_args_allowed(
                                    sub_name_str,
                                    sub_perm,
                                    sub_args,
                                ));
                    if headless_blocked {
                        Decision::Deny
                    } else {
                        let base_dec = active_policy.decide_resources_for_args_with_taint(
                            &sub_name,
                            sub_perm,
                            sub_args,
                            active_policy.active_workspace.as_deref(),
                            self.conversation_id.as_ref(),
                            active_taint,
                        );
                        if sink_blocked {
                            base_dec.max(Decision::AskUser)
                        } else {
                            base_dec
                        }
                    }
                }
                None => Decision::Deny,
            };
            worst = worst.max(sub_dec);
            let sub_prov = self.registry.declared_provenance(&sub_name);
            if sub_perm == Permission::Network
                || sub_prov == Some(llm_tool::ToolProvenance::UntrustedNetwork)
            {
                st.batch_network_taint = true;
            }
            if sub_name_str.contains(MCP_NAMESPACE_SEP)
                || sub_prov == Some(llm_tool::ToolProvenance::ExternalMcp)
            {
                st.batch_mcp_taint = true;
            }
        }
        worst
    }

    pub(super) async fn evaluate_approvals(
        &self,
        calls: &[ParsedToolCall],
        turn_taint: &TurnTaint,
    ) -> Vec<ApprovalOutcome> {
        let mut outcomes = Vec::with_capacity(calls.len());
        let mut pending = Vec::new();
        let mut batch_network_taint = turn_taint.has_network_taint();
        let mut batch_mcp_taint = turn_taint.has_external_mcp_taint();
        let is_yolo = self.mode == SessionExecutionMode::Yolo
            || self.registry.policy().execution_mode == SessionExecutionMode::Yolo;

        for (slot, call) in calls.iter().enumerate() {
            let tool_name = ToolName::new(&call.name);
            let declared_perm = self.registry.declared_permission(&tool_name);
            let mut perm = declared_perm.unwrap_or(Permission::Dangerous);
            let declared_prov = self.registry.declared_provenance(&tool_name);
            let is_tainted = batch_network_taint || batch_mcp_taint;
            let active_taint = is_tainted && !is_yolo;
            let active_policy = self.registry.effective_policy();

            let mut initial_decision = match declared_perm {
                Some(_) if self.mode == SessionExecutionMode::PlanReadOnly => {
                    if crate::hardening::PlanCapabilitySet::READ_ONLY.allows_tool(&call.name, perm)
                        || active_policy.are_plan_artifact_args_allowed(&call.name, &call.arguments)
                    {
                        Decision::Approve
                    } else {
                        Decision::Deny
                    }
                }
                Some(_) => {
                    let sink_blocked = is_tainted_sink_blocked(active_taint, &call.name);
                    if sink_blocked && !self.has_custom_approval_provider {
                        Decision::Deny
                    } else {
                        let base_dec = active_policy.decide_resources_for_args_with_taint(
                            &tool_name,
                            perm,
                            &call.arguments,
                            active_policy.active_workspace.as_deref(),
                            self.conversation_id.as_ref(),
                            active_taint,
                        );
                        if sink_blocked {
                            base_dec.max(Decision::AskUser)
                        } else {
                            base_dec
                        }
                    }
                }
                None => Decision::Deny,
            };

            if call.name == crate::names::TOOL_NAME_BATCH {
                let mut sub_state = BatchSubcallEvalState {
                    is_yolo,
                    perm,
                    batch_network_taint,
                    batch_mcp_taint,
                };
                let batch_sub_dec = self.evaluate_batch_subcalls_decision(
                    &call.arguments,
                    &active_policy,
                    &mut sub_state,
                );
                perm = sub_state.perm;
                batch_network_taint = sub_state.batch_network_taint;
                batch_mcp_taint = sub_state.batch_mcp_taint;
                initial_decision = initial_decision.max(batch_sub_dec);
            }

            let effective_tainted = is_tainted || batch_network_taint || batch_mcp_taint;
            let outcome = match initial_decision {
                Decision::Approve => ApprovalOutcome::Approved,
                Decision::Deny => ApprovalOutcome::Denied,
                Decision::AskUser if is_yolo => ApprovalOutcome::Approved,
                Decision::AskUser
                    if !self.has_custom_approval_provider
                        && effective_tainted
                        && !crate::taint::TurnTaint::UntrustedNetwork
                            .is_headless_tool_call_with_args_allowed(
                                &call.name,
                                perm,
                                &call.arguments,
                            ) =>
                {
                    ApprovalOutcome::Denied
                }
                Decision::AskUser => {
                    pending.push(PendingApproval {
                        slot,
                        call,
                        permission: perm,
                    });
                    ApprovalOutcome::Denied
                }
            };
            outcomes.push(outcome);
            if perm == Permission::Network
                || declared_prov == Some(llm_tool::ToolProvenance::UntrustedNetwork)
            {
                batch_network_taint = true;
            }
            if call.name.contains(MCP_NAMESPACE_SEP)
                || declared_prov == Some(llm_tool::ToolProvenance::ExternalMcp)
            {
                batch_mcp_taint = true;
            }
        }

        if batch_network_taint || batch_mcp_taint {
            let mut effective_batch_taint = turn_taint.clone();
            if batch_network_taint && !effective_batch_taint.has_network_taint() {
                effective_batch_taint.record_network_access("batch://intra_turn");
            }
            if batch_mcp_taint {
                effective_batch_taint.record_external_mcp();
            }
            self.registry
                .publish_active_turn_taint(&effective_batch_taint);
        }

        let answers = futures::future::join_all(
            pending
                .iter()
                .map(|p| self.request_approval_with_timeout(p.call, p.permission)),
        )
        .await;
        for (request, answer) in pending.iter().zip(answers) {
            if let Some(slot) = outcomes.get_mut(request.slot) {
                *slot = answer;
            } else {
                tracing::error!(
                    slot = request.slot,
                    tool = %request.call.name,
                    "approval answer has no matching call slot; keeping denial"
                );
            }
        }
        outcomes
    }

    async fn request_approval_with_timeout(
        &self,
        call: &ParsedToolCall,
        permission: Permission,
    ) -> ApprovalOutcome {
        let Ok(approved) = crate::tools::schedule::driver::timeout_future(
            self.approval_timeout,
            self.approval_provider.request_approval(call, permission),
        )
        .await
        else {
            tracing::warn!(
                tool = %call.name,
                call_id = %call.id.as_str(),
                timeout_ms = self.approval_timeout.as_millis(),
                "approval request expired; denying tool call"
            );
            return ApprovalOutcome::TimedOut { permission };
        };
        ApprovalOutcome::from_answer(approved)
    }

    pub(super) async fn execute_tools<F>(
        &self,
        calls: &[ParsedToolCall],
        approvals: &[ApprovalOutcome],
        on_event: &mut F,
    ) -> Result<Vec<HardenedToolOutput>, MissingWorkspaceError>
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        let yield_event = Yielded {
            expected_idle: estimate_expected_idle(&self.registry, calls),
        };
        if let Some(ref handler) = self.yield_handler {
            handler.on_yield(yield_event);
        }
        on_event(AgentLoopEvent::Yielded(yield_event));

        for call in calls {
            on_event(AgentLoopEvent::ToolExecutionStarted {
                call_id: call.id.clone(),
                name: ToolName::new(&call.name),
            });
        }

        let active_run_id = self.inbox.as_ref().map_or_else(
            || self.registry.execution_context().run_id.clone(),
            |(rid, _)| rid.clone(),
        );
        let active_vault = self.registry.active_surrogate_vault();
        let tool_ctx = if let Some(existing) = crate::tool_outcome::current_tool_ctx() {
            existing
                .with_run_id(active_run_id)
                .with_optional_surrogate_vault(active_vault)
        } else {
            let workspace = self
                .registry
                .workspace_context()
                .ok_or(MissingWorkspaceError)?;
            let (ctx, events_rx) = crate::tool_outcome::ToolCtx::with_channel(
                crate::subagent::CancellationToken::new(),
                Arc::new(workspace.snapshot()),
            );
            tracing::trace!(
                capacity = events_rx.max_capacity(),
                "agent loop ToolCtx created; tool stream events are not forwarded"
            );
            ctx.with_run_id(active_run_id)
                .with_optional_surrogate_vault(active_vault)
        };
        let decisions: Vec<Decision> = approvals.iter().map(|a| a.decision()).collect();
        let waves = crate::inbox::ToolExecutor::partition_waves(&self.registry, calls);
        let mut outputs_slot: Vec<Option<HardenedToolOutput>> = vec![None; calls.len()];
        let scoped = crate::tool_outcome::with_tool_ctx(tool_ctx, async {
            for wave in waves {
                self.execute_wave(wave, &decisions, &mut outputs_slot).await;
            }
            Ok(serde_json::Value::Bool(true))
        })
        .await;
        if let Err(err) = scoped {
            tracing::error!(error = %err, "tool batch scope reported an error");
        }

        let outputs = calls
            .iter()
            .zip(approvals)
            .zip(outputs_slot)
            .map(|((call, approval), slot)| match (approval, slot) {
                (ApprovalOutcome::TimedOut { permission }, _) => {
                    approval_timeout_output(call, *permission)
                }
                (_, Some(out)) => out,
                (_, None) => missing_output(call),
            })
            .collect::<Vec<_>>();

        for out in &outputs {
            on_event(AgentLoopEvent::ToolExecutionCompleted {
                call_id: out.id.clone(),
                name: out.name.clone(),
                is_error: out.is_error,
                provenance: out.provenance.clone(),
            });
        }
        Ok(outputs)
    }

    async fn execute_wave(
        &self,
        wave: crate::inbox::ToolExecutionWave,
        decisions: &[Decision],
        outputs_slot: &mut [Option<HardenedToolOutput>],
    ) {
        let mut wave_calls = Vec::with_capacity(wave.calls.len());
        let mut wave_decisions = Vec::with_capacity(wave.calls.len());
        let mut wave_indices = Vec::with_capacity(wave.calls.len());
        for (orig_idx, side_effect_class, call) in wave.calls {
            tracing::trace!(
                orig_idx,
                ?side_effect_class,
                tool = %call.name,
                "scheduling wave call"
            );
            let Some(&decision) = decisions.get(orig_idx) else {
                tracing::error!(
                    orig_idx,
                    tool = %call.name,
                    "tool wave call has no approval decision; skipping execution"
                );
                continue;
            };
            wave_indices.push(orig_idx);
            wave_calls.push(call);
            wave_decisions.push(decision);
        }
        let max_parallel = if wave.is_parallel_read_only {
            self.budgets.max_parallel_tool_calls
        } else {
            1
        };
        let wave_outputs = execute_batch_hardened(
            &self.registry,
            &wave_calls,
            &wave_decisions,
            self.conversation_id.as_ref(),
            max_parallel,
        )
        .await;
        if wave_outputs.len() != wave_indices.len() {
            tracing::error!(
                expected = wave_indices.len(),
                actual = wave_outputs.len(),
                "execute_batch_hardened returned a misaligned output count"
            );
        }
        for (orig_idx, out) in wave_indices.into_iter().zip(wave_outputs) {
            if let Some(slot) = outputs_slot.get_mut(orig_idx) {
                *slot = Some(out);
            } else {
                tracing::error!(orig_idx, "tool output index out of range; dropping");
            }
        }
    }

    #[must_use]
    pub(super) fn build_assistant_message(
        ids: &RunIdScope,
        step: usize,
        text: &str,
        reasoning: &str,
        calls: &[ParsedToolCall],
        messages: &[Message],
    ) -> Message {
        let mut content = Vec::new();
        if !reasoning.is_empty() {
            content.push(ContentPart::Reasoning(reasoning.to_owned()));
        }
        if !text.is_empty() {
            content.push(ContentPart::Text(text.to_owned()));
        }
        for call in calls {
            content.push(ContentPart::ToolCall {
                id: call.id.clone(),
                name: call.name.clone(),
                arguments: call.arguments_raw.clone(),
            });
        }
        let id = ids.assistant_message_id(step);
        let provider_reasoning_meta = crate::types::lookup_message_provider_meta(&id).map(Box::new);
        Message {
            id,
            role: Role::Assistant,
            content,
            meta: MessageMeta {
                created_at: Some(unix_now_secs()),
                parent: messages.last().map(|m| m.id.clone()),
                provider_reasoning_meta,
                ..Default::default()
            },
        }
    }

    #[must_use]
    pub(super) fn build_tool_message(
        ids: &RunIdScope,
        step: usize,
        outputs: &[HardenedToolOutput],
        parent_id: MessageId,
    ) -> Message {
        let content = outputs
            .iter()
            .map(|out| ContentPart::ToolResult {
                id: out.id.clone(),
                output: out.output.clone(),
                is_error: out.is_error,
            })
            .collect();
        Message {
            id: ids.tool_message_id(step),
            role: Role::Tool,
            content,
            meta: MessageMeta {
                created_at: Some(unix_now_secs()),
                parent: Some(parent_id),
                ..Default::default()
            },
        }
    }

    pub(super) fn record_message_in_search_indices(&self, msg: &Message) {
        let exec_ctx = self.registry.execution_context();
        let trajectory_id = self
            .conversation_id
            .as_ref()
            .map_or_else(|| exec_ctx.run_id.clone(), |c| c.as_str().to_owned());
        let role_str = msg.role.as_str();
        let timestamp_ms = msg.timestamp_ms();
        let combined =
            msg.extract_bounded_searchable_text(crate::tools::conversation::MAX_INDEXED_TURN_BYTES);
        if !combined.is_empty() {
            exec_ctx.mailbox_hub.record_turn_with_timestamp(
                &trajectory_id,
                role_str,
                DEFAULT_AGENT_MAILBOX_SENDER,
                &combined,
                timestamp_ms,
            );
            exec_ctx
                .history_index
                .add_turn_with_timestamp(role_str, combined, timestamp_ms);
        }
    }
}

#[must_use]
fn unix_now_secs() -> u64 {
    flm_common::Clock::now_epoch_ms().div_euclid(MILLIS_PER_SEC)
}

#[must_use]
fn approval_timeout_output(call: &ParsedToolCall, permission: Permission) -> HardenedToolOutput {
    let name = ToolName::new(&call.name);
    let err = ToolError::PermissionDenied {
        name: name.clone(),
        permission,
        reason: APPROVAL_TIMEOUT_REASON.to_owned(),
    };
    HardenedToolOutput::error(call.id.clone(), name, &err, Provenance::Local)
}

#[must_use]
pub(super) fn missing_output(call: &ParsedToolCall) -> HardenedToolOutput {
    tracing::error!(
        tool = %call.name,
        call_id = %call.id.as_str(),
        "tool call produced no output slot; reporting internal error"
    );
    let name = ToolName::new(&call.name);
    let err = ToolError::Internal {
        name: name.clone(),
        message: MISSING_OUTPUT_MESSAGE.to_owned(),
    };
    HardenedToolOutput::error(call.id.clone(), name, &err, Provenance::Local)
}
