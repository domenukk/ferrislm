//! Submodule `planner_tail` extracted from `planner.rs` (`L113.B`).

pub(super) use super::*;

#[derive(serde::Serialize)]
struct CompactionSummaryStatsWire {
    prompt_tokens: u32,
    tokens_generated: u32,
}

pub(super) fn stamp_summary_message_token_stats(
    messages: &mut [Message],
    summary_id: Option<&MessageId>,
    before_tokens: u32,
    after_tokens: u32,
) {
    let target_msg = match summary_id {
        Some(id) => messages.iter_mut().find(|m| &m.id == id),
        None => messages
            .iter_mut()
            .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)),
    };
    let Some(msg) = target_msg else {
        return;
    };
    match serde_json::to_string(&CompactionSummaryStatsWire {
        prompt_tokens: before_tokens,
        tokens_generated: after_tokens,
    }) {
        Ok(encoded) => {
            msg.meta.stats = Some(encoded);
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed encoding compaction summary stats");
        }
    }
}

impl ContextPlanner {
    fn shrink_protected_tail_to_fit(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
    ) -> u32 {
        let available = self.config.available_tokens();
        if self.estimate_total(messages, tools) <= available {
            return 0;
        }
        // 1. Elide unbookmarked tool results even inside the final turn when downsizing context windows.
        let msg_len = messages.len();
        self.degrade_tool_results_in_range(messages, tools, bookmarks, msg_len, available);
        if self.estimate_total(messages, tools) <= available {
            return 0;
        }
        // 2. Evict intermediate assistant/tool steps before the final message while preserving
        // leading `Role::User` turn anchors and `Assistant(tool_calls) + Tool` pair atomicity so
        // Gemini/OpenAI/Anthropic never receive an orphaned `functionCall` without a preceding user turn.
        let mut extra_removed = 0u32;
        while self.estimate_total(messages, tools) > available && messages.len() > 2 {
            let last_idx = messages.len() - 1;
            let user_count = messages.iter().filter(|m| m.role == Role::User).count();
            let pair_candidate = messages.iter().enumerate().find_map(|(idx, m)| {
                if idx >= last_idx
                    || m.role != Role::Assistant
                    || m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
                {
                    return None;
                }
                let mut group_end = idx.saturating_add(1);
                while group_end < messages.len()
                    && messages
                        .get(group_end)
                        .is_some_and(|next| next.role == Role::Tool)
                {
                    group_end = group_end.saturating_add(1);
                }
                (group_end <= last_idx).then_some((idx, group_end))
            });
            if let Some((start, end)) = pair_candidate {
                let removed = messages.drain(start..end).count();
                extra_removed = extra_removed.saturating_add(usize_to_u32(removed));
                continue;
            }
            let Some(cand_idx) = messages.iter().enumerate().position(|(idx, m)| {
                idx < last_idx
                    && m.role != Role::System
                    && m.role != Role::Tool
                    && !(m.role == Role::User && user_count <= 1)
                    && !(m.role == Role::Assistant
                        && messages
                            .get(idx.saturating_add(1))
                            .is_some_and(|next| next.role == Role::Tool))
                    && !m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
            }) else {
                break;
            };
            let _removed = messages.remove(cand_idx);
            extra_removed = extra_removed.saturating_add(1);
        }
        if self.estimate_total(messages, tools) <= available {
            return extra_removed;
        }
        // 3. If the summary node itself plus the final message still exceed a small target window,
        // compact the summary node to a minimal header before truncating the final message.
        if let Some(sum_msg) = messages
            .iter_mut()
            .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
            && let Some(ContentPart::Text(sum_text)) = sum_msg.content.first_mut()
            && sum_text.len() > 256
        {
            let had_untrusted_summary =
                sum_text.contains(crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN);
            let inner = sum_text
                .strip_prefix(SUMMARY_NODE_HEADER)
                .unwrap_or(sum_text.as_str());
            let inner = inner.strip_suffix(SUMMARY_NODE_FOOTER).unwrap_or(inner);
            let capped = Self::truncate_preview(inner);
            if had_untrusted_summary
                && !capped.contains(crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE)
            {
                *sum_text = format!(
                    "{SUMMARY_NODE_HEADER}{}{capped}{}{SUMMARY_NODE_FOOTER}",
                    crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_OPEN,
                    crate::quarantine::TAG_COMPACTED_UNTRUSTED_SUMMARY_CLOSE
                );
            } else {
                *sum_text = format!("{SUMMARY_NODE_HEADER}{capped}{SUMMARY_NODE_FOOTER}");
            }
        }
        // 4. If the final message itself exceeds the remaining token budget (e.g. a 10k-token paste
        // from a 128k model carried into a 2k model), middle-elide its oversized text/tool part.
        while self.estimate_total(messages, tools) > available {
            let mut shortened = false;
            if let Some(last_msg) = messages.last_mut()
                && last_msg.role != Role::System
            {
                for part in &mut last_msg.content {
                    let text_ref = match part {
                        ContentPart::Text(t) | ContentPart::ToolResult { output: t, .. } => Some(t),
                        _ => None,
                    };
                    if let Some(t) = text_ref {
                        if let Some((open_tag, close_tag, inner)) =
                            crate::quarantine::strip_outer_quarantine_tags(t)
                        {
                            if inner.len() > 64 {
                                let keep_half = inner.len().div_euclid(4).max(16);
                                let head_end = inner.floor_char_boundary(keep_half);
                                let tail_start =
                                    inner.ceil_char_boundary(inner.len().saturating_sub(keep_half));
                                *t = format!(
                                    "{open_tag}\n{} [... elided ...] {}\n{close_tag}",
                                    &inner[..head_end],
                                    &inner[tail_start..]
                                );
                                shortened = true;
                                break;
                            }
                        } else if t.len() > 64 {
                            let keep_half = t.len().div_euclid(4).max(16);
                            let head_end = t.floor_char_boundary(keep_half);
                            let tail_start =
                                t.ceil_char_boundary(t.len().saturating_sub(keep_half));
                            *t =
                                format!("{} [... elided ...] {}", &t[..head_end], &t[tail_start..]);
                            shortened = true;
                            break;
                        }
                    }
                }
            }
            if !shortened {
                break;
            }
        }
        extra_removed
    }

    pub(super) fn roll_summary_and_evict(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        before_tokens: u32,
        initial_breakdown: &ContextBudgetBreakdown,
    ) -> Result<ContextCompactedEvent, ContextError> {
        let available = self.config.available_tokens();
        let (
            evicted_turns,
            mut removed_messages,
            preserved_bookmarks_count,
            preserved_user_prompts_count,
            summary_preview,
            summary_id,
        ) = self.evict_oldest_turns(messages, tools, bookmarks, false);

        if self.estimate_total(messages, tools) > available {
            let extra = self.shrink_protected_tail_to_fit(messages, tools, bookmarks);
            removed_messages = removed_messages.saturating_add(extra);
        }

        let after_tokens = self.estimate_total(messages, tools);
        if after_tokens > available {
            return Err(ContextError::ContextExhausted {
                system_tokens: initial_breakdown.system_tokens,
                tools_tokens: initial_breakdown.tools_tokens,
                available_tokens: available,
                tool_count: tools.len(),
            });
        }
        stamp_summary_message_token_stats(
            messages,
            summary_id.as_ref(),
            before_tokens,
            after_tokens,
        );

        Ok(ContextCompactedEvent {
            before_tokens,
            after_tokens,
            evicted_turns,
            removed_messages,
            preserved_bookmarks_count,
            preserved_user_prompts_count,
            summary_preview,
            summary_generated: summary_id.is_some(),
            summary_message_id: summary_id,
        })
    }

    /// Plans context token budget, performing compaction if budget limits are exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ContextExhausted`] if pinned prompt and tool specs exceed capacity.
    pub fn plan_and_compact(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
    ) -> Result<(Vec<Message>, Option<ContextCompactedEvent>), ContextError> {
        self.plan_and_compact_with_bookmarks(messages, tools, None)
    }

    /// Plans context token budget with salience, bookmark preservation, and Zone 2 terminal activity (`L92.C.2`).
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ContextExhausted`] if pinned prompt and tool specs exceed capacity.
    pub fn plan_and_compact_with_bookmarks(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
    ) -> Result<(Vec<Message>, Option<ContextCompactedEvent>), ContextError> {
        self.plan_and_compact_with_terminal(
            messages,
            tools,
            bookmarks,
            self.terminal_sink.as_deref(),
        )
    }

    /// Plans context token budget and injects `<recent_terminal_activity>` into Zone 2 when `sink` has shared activity (`L92.C.2`).
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::ContextExhausted`] if pinned prompt and tool specs exceed capacity.
    pub fn plan_and_compact_with_terminal(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        sink: Option<&dyn crate::terminal::TerminalExecutionSink>,
    ) -> Result<(Vec<Message>, Option<ContextCompactedEvent>), ContextError> {
        let mut planned_input = messages.to_vec();
        if let Some(terminal_sink) = sink {
            let _digest =
                self.inject_zone2_recent_terminal_activity(&mut planned_input, terminal_sink);
        }
        let _decayed = Self::decay_stale_untrusted_tool_outputs(
            &mut planned_input,
            bookmarks,
            DEFAULT_UNTRUSTED_TOOL_DECAY_TURNS,
        );
        let messages = planned_input.as_slice();
        let initial_breakdown = self.compute_breakdown(messages, tools);
        let available = self.config.available_tokens();
        let trigger_limit = if self.policy.auto_compact_trigger_pct
            < crate::context::budget::DEFAULT_AUTO_COMPACT_TRIGGER_PCT
        {
            self.policy.trigger_threshold_tokens(available)
        } else {
            available
        };
        if !initial_breakdown.exceeds_budget()
            && initial_breakdown.total_used_tokens <= trigger_limit
        {
            return Ok((planned_input, None));
        }

        let before_tokens = initial_breakdown.total_used_tokens;
        Self::validate_pinned_capacity(&initial_breakdown, tools.len(), available)?;

        let mut current_messages = planned_input;
        let preserved_turns = self.policy.preserved_recent_turns.max(1);
        let tail_idx = Self::protected_tail_start_idx(&current_messages, preserved_turns);

        let has_active_bookmarks = bookmarks.is_some_and(|b| !b.is_empty());
        if tail_idx > 0 {
            if self.policy.strip_historical_reasoning
                && let Some(prefix) = current_messages.get_mut(..tail_idx)
            {
                Self::strip_reasoning_parts(prefix);
            }
            if !has_active_bookmarks
                && self.estimate_total(&current_messages, tools) <= trigger_limit
            {
                let after_tokens = self.estimate_total(&current_messages, tools);
                return Ok((
                    current_messages,
                    Some(ContextCompactedEvent {
                        before_tokens,
                        after_tokens,
                        evicted_turns: 0,
                        removed_messages: 0,
                        preserved_bookmarks_count: 0,
                        preserved_user_prompts_count: 0,
                        summary_preview: "Stripped intermediate reasoning traces.".to_owned(),
                        summary_generated: false,
                        summary_message_id: None,
                    }),
                ));
            }
            if self.policy.elide_unbookmarked_tool_results {
                let elide_limit = if has_active_bookmarks {
                    tail_idx
                } else {
                    Self::protected_tail_start_idx(&current_messages, 1)
                };
                self.degrade_tool_results_in_range(
                    &mut current_messages,
                    tools,
                    bookmarks,
                    elide_limit,
                    trigger_limit,
                );
            }
            if !has_active_bookmarks
                && self.estimate_total(&current_messages, tools) <= trigger_limit
            {
                let after_tokens = self.estimate_total(&current_messages, tools);
                return Ok((
                    current_messages,
                    Some(ContextCompactedEvent {
                        before_tokens,
                        after_tokens,
                        evicted_turns: 0,
                        removed_messages: 0,
                        preserved_bookmarks_count: 0,
                        preserved_user_prompts_count: 0,
                        summary_preview: "Elided large historical tool outputs.".to_owned(),
                        summary_generated: false,
                        summary_message_id: None,
                    }),
                ));
            }
        }

        let event = self.roll_summary_and_evict(
            &mut current_messages,
            tools,
            bookmarks,
            before_tokens,
            &initial_breakdown,
        )?;

        Ok((current_messages, Some(event)))
    }

    /// Unconditionally compacts all older turns outside the last `policy.preserved_recent_turns`
    /// turns into the rolling summary node (preserving bookmarks and initial user prompts)
    /// and returns a rich [`ContextCompactedEvent`].
    pub fn force_compact(
        &self,
        messages: &mut Vec<Message>,
        tools: &[ToolSpec],
        bookmarks: &BookmarkStore,
    ) -> ContextCompactedEvent {
        let before_tokens = self.estimate_total(messages, tools);
        let preserved_turns = self.policy.preserved_recent_turns.max(1);

        let tail_idx = Self::protected_tail_start_idx(messages, preserved_turns);
        if tail_idx > 0 {
            if self.policy.strip_historical_reasoning
                && let Some(prefix) = messages.get_mut(..tail_idx)
            {
                Self::strip_reasoning_parts(prefix);
            }
            if self.policy.elide_unbookmarked_tool_results {
                let available = self.config.available_tokens();
                self.degrade_tool_results_in_range(
                    messages,
                    tools,
                    Some(bookmarks),
                    tail_idx,
                    available,
                );
            }
        }

        let (
            evicted_turns,
            removed_messages,
            preserved_bookmarks_count,
            preserved_user_prompts_count,
            summary_preview,
            summary_id,
        ) = self.evict_oldest_turns(messages, tools, Some(bookmarks), true);

        let after_tokens = self.estimate_total(messages, tools);
        stamp_summary_message_token_stats(
            messages,
            summary_id.as_ref(),
            before_tokens,
            after_tokens,
        );

        ContextCompactedEvent {
            before_tokens,
            after_tokens,
            evicted_turns,
            removed_messages,
            preserved_bookmarks_count,
            preserved_user_prompts_count,
            summary_preview,
            summary_generated: summary_id.is_some(),
            summary_message_id: summary_id,
        }
    }
}

pub(super) struct SummaryInputs<'a> {
    pub(super) existing_user_prompts: &'a [String],
    pub(super) all_evicted: &'a [Message],
    pub(super) bookmarks_xml: &'a str,
    pub(super) existing_files: &'a [PreservedWorkspaceFile],
    pub(super) existing_skills: &'a [String],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MessageMeta, types::ToolCallId};

    #[test]
    fn test_compaction_preserves_skills_tools_initial_prompt_last_prompt_recent_messages_and_read_files()
     {
        let planner = ContextPlanner::default();
        let bookmarks = BookmarkStore::new();
        let tools = vec![ToolSpec::new(
            "file_read".into(),
            "Read a file",
            serde_json::json!({"type": "object"}),
        )];

        let mut messages = vec![
            Message::new(Role::System, "System prompt with <skills> catalog"),
            // Turn 1 (Initial user prompt + skill activation + file_read of src/main.rs)
            Message::new(
                Role::User,
                "INITIAL GOAL: Build the unified model tier scheduler.",
            ),
            Message {
                id: MessageId::new("asst_1"),
                role: Role::Assistant,
                content: vec![
                    ContentPart::ToolCall {
                        id: ToolCallId::new("call_skill_1"),
                        name: "read_skill".to_owned(),
                        arguments: r#"{"name":"filesystem"}"#.to_owned(),
                    },
                    ContentPart::ToolCall {
                        id: ToolCallId::new("call_read_1"),
                        name: "file_read".to_owned(),
                        arguments: r#"{"path":"crates/flm-runtime/src/tier_scheduler.rs"}"#
                            .to_owned(),
                    },
                ],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("tool_1"),
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    id: ToolCallId::new("call_read_1"),
                    output: "pub struct SmartTierScheduler; // 500 lines of code...".to_owned(),
                    is_error: false,
                }],
                meta: MessageMeta::default(),
            },
            // Turn 2 (Recent protected turn -2)
            Message::new(Role::User, "Now inspect crates/flm-config/src/tiers.rs"),
            Message {
                id: MessageId::new("asst_2"),
                role: Role::Assistant,
                content: vec![ContentPart::ToolCall {
                    id: ToolCallId::new("call_read_recent"),
                    name: "file_read".to_owned(),
                    arguments: r#"{"path":"crates/flm-config/src/tiers.rs"}"#.to_owned(),
                }],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("tool_2"),
                role: Role::Tool,
                content: vec![ContentPart::ToolResult {
                    id: ToolCallId::new("call_read_recent"),
                    output: "RECENT_FILE_CONTENT_MUST_REMAIN_VERBATIM_IN_TAIL".to_owned(),
                    is_error: false,
                }],
                meta: MessageMeta::default(),
            },
            // Turn 3 (Last user prompt, protected turn -1)
            Message::new(
                Role::User,
                "LAST PROMPT: Verify active conversations trickle to top.",
            ),
        ];

        let event = planner.force_compact(&mut messages, &tools, &bookmarks);
        assert!(event.summary_generated);

        // 1. System prompt & tools preserved
        assert_eq!(messages[0].role, Role::System);
        assert!(format!("{:?}", messages[0].content).contains("<skills>"));

        // 2. Summary node contains Initial User Prompt, Preserved Workspace Files (`tier_scheduler.rs` + `tiers.rs`), and Preserved Active Skills (`filesystem`)
        let summary_text = format!("{:?}", messages[1].content);
        assert!(
            summary_text.contains("INITIAL GOAL: Build the unified model tier scheduler."),
            "initial user prompt must be preserved in <preserved_user_prompts>"
        );
        assert!(
            summary_text.contains("crates/flm-runtime/src/tier_scheduler.rs"),
            "evicted file_read path must be preserved in <preserved_workspace_files>"
        );
        assert!(
            summary_text.contains("call_read_1"),
            "evicted file_read observation ref ID must be preserved for recall"
        );
        assert!(
            summary_text.contains("<preserved_active_skills>filesystem</preserved_active_skills>"),
            "activated skills must be preserved in <preserved_active_skills>"
        );

        // 3. Recent turns (Turn 2 & Turn 3: Last user prompt + recent file_read output) remain 100% verbatim in the tail!
        let all_tail_text: String = messages[2..]
            .iter()
            .map(|m| format!("{:?}", m.content))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            all_tail_text.contains("RECENT_FILE_CONTENT_MUST_REMAIN_VERBATIM_IN_TAIL"),
            "recent file_read output inside protected tail turns must remain un-elided"
        );
        assert!(
            format!("{:?}", messages.last().expect("last msg").content)
                .contains("LAST PROMPT: Verify active conversations trickle to top."),
            "last user prompt must remain at the end of messages"
        );

        // 4. Multi-generation Compaction #2: append 2 more turns and compact again -> Turn 1's initial prompt,
        // `tier_scheduler.rs` file_read, and `filesystem` skill MUST still survive inside the summary node!
        messages.push(Message::new(Role::Assistant, "Checked overview.rs"));
        messages.push(Message::new(Role::User, "Follow-up turn 4"));
        messages.push(Message::new(Role::Assistant, "Updated UI"));
        messages.push(Message::new(Role::User, "FINAL PROMPT TURN 5"));

        let event2 = planner.force_compact(&mut messages, &tools, &bookmarks);
        assert!(event2.summary_generated);
        let summary_after_2 = format!("{:?}", messages[1].content);
        assert!(
            summary_after_2.contains("INITIAL GOAL: Build the unified model tier scheduler."),
            "initial user prompt must survive across multiple compactions"
        );
        assert!(
            summary_after_2.contains("crates/flm-runtime/src/tier_scheduler.rs"),
            "read file paths from Compaction #1 must survive Compaction #2"
        );
        assert!(
            summary_after_2.contains("filesystem"),
            "activated skills from Compaction #1 must survive Compaction #2"
        );
        assert!(
            format!("{:?}", messages.last().expect("last msg").content)
                .contains("FINAL PROMPT TURN 5"),
            "newest user prompt must remain at the end after Compaction #2"
        );
    }

    const TODO_PENDING_TEXT: &str = "Wire ToolCallId into ChatMessage";
    const TODO_DONE_TEXT: &str = "Parse V4A patches";
    const TODO_CANCELLED_TEXT: &str = "Rewrite parser in C";
    const PLAN_MARKER: &str = "PLAN_STEP_ONE_MUST_SURVIVE_COMPACTION";
    const PLAN_SESSION_ID: &str = "compaction-plan-test";

    #[test]
    fn compaction_preserves_live_todos_plan_and_bookmarks_across_generations() {
        use crate::tools::{
            plan_mode::SharedPlanModeState,
            todo_tool::{SharedTodoStore, TodoItem, TodoPriority, TodoStatus},
        };

        let workspace = std::env::temp_dir().join(format!(
            "flm_l165_d5_{}_{}",
            std::process::id(),
            PLAN_SESSION_ID
        ));
        let plan_state = SharedPlanModeState::new(workspace.clone());
        let plan_rel = plan_state.snapshot().plan_file_path;
        let plan_abs = workspace.join(&plan_rel);
        std::fs::create_dir_all(plan_abs.parent().expect("plan dir")).expect("mkdir plan dir");
        std::fs::write(&plan_abs, format!("# Plan\n1. {PLAN_MARKER}\n")).expect("write plan");

        let todos = SharedTodoStore::new();
        let item = |id: &str, content: &str, status| TodoItem {
            id: id.to_owned(),
            content: content.to_owned(),
            status,
            priority: TodoPriority::High,
        };
        let _summary = todos.write_todos(
            None,
            vec![
                item("1", TODO_DONE_TEXT, TodoStatus::Completed),
                item("2", TODO_PENDING_TEXT, TodoStatus::InProgress),
                item("3", TODO_CANCELLED_TEXT, TodoStatus::Cancelled),
            ],
        );

        let planner = ContextPlanner::default()
            .with_todo_store(todos.clone())
            .with_plan_mode_state(plan_state);
        let bookmarks = BookmarkStore::new();
        let tools: Vec<ToolSpec> = Vec::new();

        let mut messages = vec![Message::new(Role::System, "sys")];
        for turn in 0..4 {
            messages.push(Message::new(Role::User, format!("user turn {turn}")));
            messages.push(Message::new(
                Role::Assistant,
                format!("assistant turn {turn}"),
            ));
        }

        let summary_text = |msgs: &[Message]| -> String {
            msgs.iter()
                .find(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
                .map_or_else(String::new, |m| format!("{:?}", m.content))
        };

        let ev1 = planner.force_compact(&mut messages, &tools, &bookmarks);
        assert!(ev1.summary_generated);
        let s1 = summary_text(&messages);
        assert!(
            s1.contains("<preserved_todo_plan>"),
            "todo/plan block missing: {s1}"
        );
        assert!(s1.contains(TODO_PENDING_TEXT) && s1.contains("in_progress"));
        assert!(
            s1.contains(TODO_DONE_TEXT),
            "completed items stay so work isn't redone"
        );
        assert!(
            !s1.contains(TODO_CANCELLED_TEXT),
            "cancelled items are dropped"
        );
        assert!(
            s1.contains(PLAN_MARKER),
            "plan artifact excerpt must be preserved"
        );

        // Update the live checklist, then compact again: live state must replace the stale copy.
        let _summary = todos.write_todos(
            None,
            vec![item("2", TODO_PENDING_TEXT, TodoStatus::Completed)],
        );
        for turn in 4..7 {
            messages.push(Message::new(Role::User, format!("user turn {turn}")));
            messages.push(Message::new(
                Role::Assistant,
                format!("assistant turn {turn}"),
            ));
        }
        let ev2 = planner.force_compact(&mut messages, &tools, &bookmarks);
        assert!(ev2.summary_generated);
        let s2 = summary_text(&messages);
        assert_eq!(
            s2.matches("<preserved_todo_plan>").count(),
            1,
            "no duplicated blocks"
        );
        assert!(s2.contains(PLAN_MARKER));
        assert!(
            !s2.contains("in_progress"),
            "stale checklist status must be replaced"
        );
        assert!(
            !s2.contains(TODO_DONE_TEXT),
            "removed items must not linger"
        );

        // Without live stores the previously preserved block is carried forward verbatim.
        let bare = ContextPlanner::default();
        for turn in 7..10 {
            messages.push(Message::new(Role::User, format!("user turn {turn}")));
            messages.push(Message::new(
                Role::Assistant,
                format!("assistant turn {turn}"),
            ));
        }
        let _ev3 = bare.force_compact(&mut messages, &tools, &bookmarks);
        let s3 = summary_text(&messages);
        assert!(s3.contains(PLAN_MARKER) && s3.contains(TODO_PENDING_TEXT));

        if let Err(err) = std::fs::remove_dir_all(&workspace) {
            tracing::debug!(error = %err, "temp workspace cleanup failed");
        }
    }
}
