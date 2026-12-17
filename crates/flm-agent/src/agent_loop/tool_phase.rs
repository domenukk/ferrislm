#![forbid(unsafe_code)]
//! Approve → Execute → Observe phase of one [`AgentLoop`] step: loop-nudged calls are answered
//! without execution (`L164.B.2`), approvals run concurrently with a timeout (`L164.B.3`), and
//! successful mutating tools advance the loop detector's workspace epoch.

use std::borrow::Cow;

use super::{
    AgentLoop, AgentLoopEvent, AgentPhase, FinishReason, ParsedTurnContent, StepContext,
    batch::{ApprovalOutcome, missing_output},
    loop_detector::LoopDetector,
    observations::repeated_tool_call_output,
};
use crate::{
    hardening::HardenedToolOutput,
    names::{ARG_QUERY, ARG_URL},
    parser::ParsedToolCall,
    permission::Permission,
    policy::Decision,
    provenance::TurnTaint,
    types::ToolName,
};

/// Taint origin recorded for untrusted network tool output without a concrete URL.
const UNTRUSTED_TOOL_OUTPUT_ORIGIN: &str = "untrusted://tool_output";
/// Taint origin recorded for network tools invoked without a URL or query argument.
const UNKNOWN_NETWORK_ORIGIN: &str = "network://unknown";
/// Separator marking an MCP-namespaced tool name (`server__tool`).
const MCP_TOOL_NAME_SEPARATOR: &str = "__";

/// Per-call admission decided by the loop detector before approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CallGate {
    /// Proceed to approval and execution.
    Execute,
    /// Repetition inside the current workspace epoch: answer with a nudge, do not execute.
    Nudge {
        /// Loop detector diagnostic.
        details: String,
    },
}

impl AgentLoop {
    pub(super) async fn process_tool_execution<F>(
        &self,
        step: usize,
        turn: ParsedTurnContent<'_>,
        gates: &[CallGate],
        ctx: &mut StepContext<'_, F>,
    ) -> Result<bool, FinishReason>
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        let assistant_msg = Self::build_assistant_message(
            ctx.ids,
            step,
            turn.clean_text,
            turn.reasoning_text,
            turn.parsed_calls,
            ctx.messages,
        );
        let asst_id = assistant_msg.id.clone();
        self.record_message_in_search_indices(&assistant_msg);
        ctx.messages.push(assistant_msg);
        if let Some(ref mut sink) = ctx.checkpoint_sink {
            sink.set_turn_taint(ctx.turn_taint);
            if let Err(err) = sink
                .checkpoint_before_tools(step, turn.parsed_calls, ctx.messages)
                .await
            {
                tracing::error!("failed writing checkpoint before tools: {err}");
                return Err(FinishReason::Error(format!(
                    "checkpoint before tools failed: {err}"
                )));
            }
        }
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Approve,
        });
        let executable = executable_calls(turn.parsed_calls, gates);
        let approvals = self.evaluate_approvals(&executable, ctx.turn_taint).await;
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Execute,
        });
        let tool_start = flm_common::Instant::now();
        let executed_res = if executable.is_empty() {
            Ok(Vec::new())
        } else {
            self.execute_tools(&executable, &approvals, ctx.on_event)
                .await
        };
        ctx.stats.tool_execution_duration = ctx
            .stats
            .tool_execution_duration
            .saturating_add(tool_start.elapsed());
        ctx.last_activity = flm_common::Instant::now();
        let executed = executed_res.map_err(|err| {
            tracing::error!(error = %err, "refusing to execute tool calls");
            FinishReason::Error(err.to_string())
        })?;
        ctx.stats.tool_calls = ctx.stats.tool_calls.saturating_add(turn.parsed_calls.len());
        let decisions: Vec<Decision> = approvals.iter().map(|a| a.decision()).collect();
        self.update_taint_from_execution(&executable, &decisions, &executed, ctx.turn_taint);
        self.record_workspace_mutations(&executable, &approvals, &executed, ctx.loop_detector);
        let outputs = merge_gated_outputs(turn.parsed_calls, gates, executed)?;
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Observe,
        });
        let tool_msg = Self::build_tool_message(ctx.ids, step, &outputs, asst_id);
        self.record_message_in_search_indices(&tool_msg);
        ctx.messages.push(tool_msg);
        if let Some(ref mut sink) = ctx.checkpoint_sink {
            sink.set_turn_taint(ctx.turn_taint);
            if let Err(err) = sink.checkpoint_after_tools(step, ctx.messages).await {
                tracing::error!("failed writing checkpoint after tools: {err}");
                return Err(FinishReason::Error(format!(
                    "checkpoint after tools failed: {err}"
                )));
            }
        }
        let terminal_reported = turn
            .parsed_calls
            .iter()
            .zip(outputs.iter())
            .any(|(call, out)| {
                call.name == crate::subagent::TOOL_NAME_REPORT_TO_PARENT && !out.is_error
            });
        if terminal_reported {
            return Err(FinishReason::Stop);
        }
        Ok(outputs.iter().any(|o| o.was_cancelled))
    }

    fn is_mutating_tool_name(&self, name: &str) -> bool {
        self.registry.get(&ToolName::new(name)).is_some_and(|tool| {
            !matches!(
                tool.permission().to_tool_effect(),
                llm_tool::ToolEffect::ReadOnly
            )
        })
    }

    fn call_mutated_workspace(&self, call: &ParsedToolCall, out: &HardenedToolOutput) -> bool {
        if call.name != crate::names::TOOL_NAME_BATCH {
            return self.is_mutating_tool_name(&call.name);
        }
        match serde_json::from_str::<crate::tools::BatchResult>(&out.output) {
            Ok(batch_res) => batch_res
                .results
                .iter()
                .any(|item| item.ok && self.is_mutating_tool_name(&item.name)),
            Err(parse_err) => {
                tracing::trace!(
                    error = %parse_err,
                    "batch output not directly deserializable as BatchResult; inspecting BatchArgs subcalls"
                );
                match serde_json::from_value::<crate::tools::BatchArgs>(call.arguments.clone()) {
                    Ok(batch_args) => batch_args
                        .calls
                        .iter()
                        .any(|sub| self.is_mutating_tool_name(&sub.name)),
                    Err(args_err) => {
                        tracing::debug!(
                            error = %args_err,
                            "failed decoding BatchArgs while checking workspace mutations"
                        );
                        false
                    }
                }
            }
        }
    }

    /// Advances the workspace epoch when any approved, successful call (including subcalls inside
    /// `batch`) has a mutating effect, so a re-run of an identical read after an edit is not
    /// treated as a loop (`L164.B.2`).
    fn record_workspace_mutations(
        &self,
        calls: &[ParsedToolCall],
        approvals: &[ApprovalOutcome],
        outputs: &[HardenedToolOutput],
        loop_detector: &mut LoopDetector,
    ) {
        let mutated = calls
            .iter()
            .zip(approvals)
            .zip(outputs)
            .any(|((call, approval), out)| {
                *approval == ApprovalOutcome::Approved
                    && !out.is_error
                    && self.call_mutated_workspace(call, out)
            });
        if mutated {
            loop_detector.note_workspace_mutation();
        }
    }

    fn update_taint_from_execution(
        &self,
        calls: &[ParsedToolCall],
        decisions: &[Decision],
        outputs: &[HardenedToolOutput],
        turn_taint: &mut TurnTaint,
    ) {
        for (idx, call) in calls.iter().enumerate() {
            if decisions.get(idx) != Some(&Decision::Approve) {
                continue;
            }
            let tool_name = ToolName::new(&call.name);
            let is_unregistered = outputs.get(idx).is_some_and(|out| {
                matches!(
                    out.provenance,
                    crate::provenance::Provenance::Unregistered { .. }
                )
            });
            if call.name.contains(MCP_TOOL_NAME_SEPARATOR) && !is_unregistered {
                turn_taint.record_external_mcp();
            }
            if let Some(out) = outputs.get(idx) {
                if crate::hardening::is_untrusted_mcp_provenance(&out.provenance) {
                    turn_taint.record_external_mcp();
                }
                if out.provenance.is_untrusted_network() {
                    let url = out
                        .provenance
                        .network_url()
                        .unwrap_or(UNTRUSTED_TOOL_OUTPUT_ORIGIN);
                    turn_taint.record_network_access(url);
                }
            }
            if tool_name.as_str() == crate::names::TOOL_NAME_VCS_CLONE {
                let url_str = call
                    .arguments
                    .get(ARG_URL)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(UNKNOWN_NETWORK_ORIGIN)
                    .to_owned();
                turn_taint.record_network_access(url_str);
            }
            if let Some(tool) = self.registry.get(&tool_name) {
                let declared_prov = tool.tool_provenance();
                if declared_prov == llm_tool::ToolProvenance::ExternalMcp {
                    turn_taint.record_external_mcp();
                } else if tool.permission() == Permission::Network
                    || declared_prov == llm_tool::ToolProvenance::UntrustedNetwork
                {
                    let raw_out = outputs.get(idx).map_or("", |o| o.output.as_str());
                    if !crate::hardening::is_trusted_local_or_loopback_target(
                        tool_name.as_str(),
                        &call.arguments,
                        raw_out,
                    ) {
                        let url_str = call
                            .arguments
                            .get(ARG_URL)
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| {
                                call.arguments
                                    .get(ARG_QUERY)
                                    .and_then(serde_json::Value::as_str)
                            })
                            .unwrap_or(UNKNOWN_NETWORK_ORIGIN)
                            .to_owned();
                        turn_taint.record_network_access(url_str);
                    }
                }
            }
        }
    }
}

/// The calls admitted by `gates`, borrowed when every call is admitted.
fn executable_calls<'a>(
    calls: &'a [ParsedToolCall],
    gates: &[CallGate],
) -> Cow<'a, [ParsedToolCall]> {
    if gates.iter().all(|gate| *gate == CallGate::Execute) {
        return Cow::Borrowed(calls);
    }
    Cow::Owned(
        calls
            .iter()
            .zip(gates)
            .filter(|(_, gate)| **gate == CallGate::Execute)
            .map(|(call, _)| call.clone())
            .collect(),
    )
}

/// Re-aligns executed outputs with the original call order, filling nudged slots.
fn merge_gated_outputs(
    calls: &[ParsedToolCall],
    gates: &[CallGate],
    executed: Vec<HardenedToolOutput>,
) -> Result<Vec<HardenedToolOutput>, FinishReason> {
    let mut executed = executed.into_iter();
    calls
        .iter()
        .zip(gates)
        .map(|(call, gate)| match gate {
            CallGate::Execute => Ok(executed.next().unwrap_or_else(|| missing_output(call))),
            CallGate::Nudge { details } => {
                repeated_tool_call_output(call, details).map_err(|err| {
                    tracing::error!(error = %err, "repeated tool call nudge failed to render");
                    FinishReason::Error(err.to_string())
                })
            }
        })
        .collect()
}
