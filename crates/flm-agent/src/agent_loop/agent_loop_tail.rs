//! Submodule `agent_loop_tail` extracted from `mod.rs` (`L113.B`).

pub(super) use super::*;

impl AgentLoop {
    pub(super) fn ensure_system_prompt(&self, messages: &mut Vec<Message>) {
        if let Some(prompt) = &self.system_prompt {
            let has_system = messages.iter().any(|m| m.role == Role::System);
            if !has_system {
                let aligned = if self.zone0_tool_specs.is_some() {
                    prompt.clone()
                } else {
                    align_system_prompt_to_radix_page(prompt, &self.registry.tool_specs())
                };
                let sys_msg = Message {
                    id: MessageId::new(SYSTEM_MESSAGE_ID),
                    role: Role::System,
                    content: vec![ContentPart::Text(aligned)],
                    meta: MessageMeta::default(),
                };
                messages.insert(0, sys_msg);
            }
        }
    }
    pub(super) fn check_wall_clock(
        &self,
        start: &Instant,
        last_activity: &Instant,
    ) -> Option<FinishReason> {
        let elapsed = match self.timeout_mode {
            AgentTimeoutMode::WallClock => start.elapsed(),
            AgentTimeoutMode::Inactivity => last_activity.elapsed(),
        };
        if elapsed >= self.budgets.wall_clock_timeout {
            Some(FinishReason::Timeout)
        } else {
            None
        }
    }
    pub(super) async fn try_await_reactive_inbox_wakeup(
        &self,
        start: &Instant,
        last_activity: &Instant,
        ids: &RunIdScope,
        messages: &mut Vec<Message>,
        turn_taint: &mut TurnTaint,
    ) -> bool {
        let exec_ctx = self.registry.execution_context();
        let (run_id, inbox) = self.inbox.as_ref().map_or_else(
            || (exec_ctx.run_id.clone(), exec_ctx.inbox.clone()),
            |(rid, ib)| (rid.clone(), ib.clone()),
        );
        let has_queued = inbox
            .slot_for_run(&run_id)
            .activity_snapshot()
            .queued_messages
            > 0;
        let has_active_tasks = exec_ctx
            .runtime
            .list_tasks()
            .iter()
            .any(|t| matches!(t.state, crate::durable::DurableAsyncTaskState::Running));
        if !has_queued && !has_active_tasks {
            return false;
        }
        let elapsed = match self.timeout_mode {
            AgentTimeoutMode::WallClock => start.elapsed(),
            AgentTimeoutMode::Inactivity => last_activity.elapsed(),
        };
        let max_wait = self
            .budgets
            .wall_clock_timeout
            .saturating_sub(elapsed)
            .min(std::time::Duration::from_secs(3));
        let wait_start = Instant::now();
        while wait_start.elapsed() < max_wait {
            for candidate_key in [&run_id, &exec_ctx.run_id] {
                if inbox
                    .slot_for_run(candidate_key)
                    .activity_snapshot()
                    .queued_messages
                    > 0
                {
                    let batch =
                        inbox.drain_messages_bounded(candidate_key, "reactive_post_turn_wakeup", 0);
                    if !batch.items.is_empty() {
                        Self::append_bounded_inbox_batch_to_history(
                            &self.registry,
                            ids,
                            messages,
                            &batch,
                            Some(turn_taint),
                        );
                        return true;
                    }
                }
            }
            let still_running = exec_ctx
                .runtime
                .list_tasks()
                .iter()
                .any(|t| matches!(t.state, crate::durable::DurableAsyncTaskState::Running));
            if !still_running {
                for candidate_key in [&run_id, &exec_ctx.run_id] {
                    let batch =
                        inbox.drain_messages_bounded(candidate_key, "reactive_post_turn_wakeup", 0);
                    if !batch.items.is_empty() {
                        Self::append_bounded_inbox_batch_to_history(
                            &self.registry,
                            ids,
                            messages,
                            &batch,
                            Some(turn_taint),
                        );
                        return true;
                    }
                }
                break;
            }
            crate::tools::schedule::driver::sleep_for_duration(std::time::Duration::from_millis(
                20,
            ))
            .await;
        }
        false
    }

    pub(super) fn append_bounded_inbox_batch_to_history(
        registry: &ToolRegistry,
        ids: &RunIdScope,
        messages: &mut Vec<Message>,
        batch: &crate::inbox_compaction::BoundedInboxBatch,
        mut turn_taint: Option<&mut TurnTaint>,
    ) {
        if !batch.items.is_empty() {
            let mut payload = batch.formatted_prompt_block.clone();
            for item in &batch.items {
                match &item.message {
                    crate::inbox::AgentInboxMessage::AsyncToolCompleted {
                        task_id,
                        tool_name,
                        output_text,
                        ..
                    } => {
                        let is_mcp = tool_name.contains("__");
                        let is_network = registry
                            .get(&ToolName::new(tool_name.as_str()))
                            .is_some_and(|t| t.permission() == Permission::Network)
                            || matches!(
                                tool_name.as_str(),
                                crate::names::TOOL_NAME_HTTP_FETCH
                                    | crate::names::TOOL_NAME_HTTP_REQUEST
                                    | crate::names::TOOL_NAME_WEB_FETCH
                                    | crate::names::TOOL_NAME_WEB_SEARCH
                                    | crate::names::TOOL_NAME_WIKIPEDIA
                                    | crate::names::TOOL_NAME_WEBVIEW_INSPECT
                                    | crate::names::TOOL_NAME_CALENDAR_QUERY
                                    | crate::names::TOOL_NAME_CONTACTS_SEARCH
                                    | crate::names::TOOL_NAME_MEDIA_OCR
                                    | crate::names::TOOL_NAME_MOBILE_EVENTS_POLL
                            );
                        let has_delims = crate::hardening::has_injection_delimiters(output_text);
                        let safe_output = if is_mcp || is_network || has_delims {
                            if let Some(taint) = turn_taint.as_deref_mut() {
                                if is_mcp {
                                    taint.record_untrusted_mcp_output(format!("mcp://{tool_name}"));
                                } else {
                                    taint
                                        .record_network_access(format!("async_tool://{tool_name}"));
                                }
                            }
                            let quarantined =
                                crate::hardening::quarantine_untrusted_tool_output(output_text);
                            crate::prompts::sanitize_prompt_interpolation(&quarantined).into_owned()
                        } else {
                            let neutralized =
                                crate::hardening::neutralize_chatml_delimiters(output_text);
                            crate::prompts::sanitize_prompt_interpolation(&neutralized).into_owned()
                        };
                        let safe_task_id = crate::hardening::escape_xml_attr(
                            &crate::prompts::sanitize_prompt_interpolation(
                                &crate::hardening::neutralize_chatml_delimiters(task_id.as_str()),
                            ),
                        );
                        let safe_tool_name = crate::hardening::escape_xml_attr(
                            &crate::prompts::sanitize_prompt_interpolation(
                                &crate::hardening::neutralize_chatml_delimiters(tool_name),
                            ),
                        );
                        payload.push_str("\n<async_tool_completed task_id=\"");
                        payload.push_str(&safe_task_id);
                        payload.push_str("\" tool=\"");
                        payload.push_str(&safe_tool_name);
                        payload.push_str("\">");
                        payload.push_str(&safe_output);
                        payload.push_str("</async_tool_completed>");
                    }
                    crate::inbox::AgentInboxMessage::SubagentReported {
                        summary, report, ..
                    } => {
                        let report_tainted = summary
                            .contains(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                            || summary.contains(crate::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG)
                            || crate::hardening::has_injection_delimiters(summary)
                            || report.key_findings.iter().any(|f| {
                                f.contains(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                                    || crate::hardening::has_injection_delimiters(f)
                            })
                            || report.artifacts.iter().any(|a| {
                                a.contains(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                                    || crate::hardening::has_injection_delimiters(a)
                            })
                            || report.modified_files.iter().any(|m| {
                                m.contains(crate::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                                    || crate::hardening::has_injection_delimiters(m)
                            });
                        if let Some(taint) = turn_taint.as_deref_mut() {
                            if report_tainted
                                || report.final_taint >= crate::taint::TurnTaint::UntrustedNetwork
                            {
                                taint.record_network_access("subagent://tainted_report");
                            } else if report.final_taint == crate::taint::TurnTaint::ExternalMcp {
                                taint.record_untrusted_mcp_output("mcp://subagent_report");
                            }
                        }
                    }
                    crate::inbox::AgentInboxMessage::EventSubscriptionTriggered {
                        topic,
                        payload: ev_payload,
                        ..
                    } => {
                        if crate::hardening::has_injection_delimiters(ev_payload)
                            && let Some(taint) = turn_taint.as_deref_mut()
                        {
                            taint.record_network_access(format!("subscription://{topic}"));
                        }
                    }
                    crate::inbox::AgentInboxMessage::IntentResultReceived {
                        resolved_handler,
                        result_payload,
                        ..
                    } => {
                        if crate::hardening::has_injection_delimiters(result_payload)
                            && let Some(taint) = turn_taint.as_deref_mut()
                        {
                            taint.record_network_access(format!("intent://{resolved_handler}"));
                        }
                    }
                    crate::inbox::AgentInboxMessage::AsyncToolMilestone {
                        tool_name,
                        preview,
                        ..
                    } => {
                        if (crate::names::is_untrusted_async_tool_name(tool_name)
                            || crate::hardening::has_injection_delimiters(preview))
                            && let Some(taint) = turn_taint.as_deref_mut()
                        {
                            taint.record_network_access(format!("async_milestone://{tool_name}"));
                        }
                    }
                    _ => {}
                }
            }
            let mut inbox_msg = Message::user(payload);
            inbox_msg.id = ids.next_injected_message_id();
            messages.push(inbox_msg);
        }
    }
}
