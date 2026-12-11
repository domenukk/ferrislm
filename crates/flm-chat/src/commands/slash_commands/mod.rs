//! Slash commands execution (`/think`, `/agent`, `/bookmark`, `/prompts`, `/compact`, `/stats`, etc.).

use flm_agent::{Message, Role};

use crate::{
    app::ChatApp,
    error::ChatError,
    events::{ChatEvent, ChatEventRecord},
    store_actor::ActorCommand,
    trajectory_view::format_prompts_table,
    tree::{ConversationTree, MessageNode},
    types::{ConversationId, MessageId, ThinkingMode, TurnExecutionStatus, current_timestamp_secs},
};
pub use crate::{
    commands::{
        custom_markdown_commands::{
            CommandSafetyPolicy, CustomCommandFileAttachment, CustomCommandFrontmatter,
            CustomCommandSourceKind, CustomMarkdownCommandRegistry, CustomMarkdownCommandTemplate,
            ExpandedCustomCommand, ShellInterpolationRecord, expand_custom_markdown_command,
            parse_custom_markdown_command, tokenize_command_arguments,
        },
        rewind::{
            RedoEntry, RedoStack, TurnDiffFileStat, TurnDiffSummary, TurnVcsGuard,
            UndoRedoDirection, UndoRedoOutcome, execute_vcs_redo, execute_vcs_undo,
            with_conversation_redo_stack,
        },
        slash_commands_ext::encode_osc52_clipboard_sequence,
    },
    slash_outcome::SlashCommandOutcome,
};

const SLASH_COMMAND_STREAM_CAPACITY: usize = 8;

impl ConversationTree {
    /// Replaces the active branch message chain with a compacted sequence of messages.
    pub fn apply_compacted_messages(&mut self, compacted: &[Message]) {
        if compacted.is_empty() {
            return;
        }
        let branch_id = self.active_branch();
        let now = current_timestamp_secs();

        for (i, msg) in compacted.iter().enumerate() {
            let parent_id = if i == 0 {
                None
            } else {
                compacted.get(i - 1).map(|m| m.id.clone())
            };
            let next_id = compacted.get(i + 1).map(|m| m.id.clone());

            if let Some(existing) = self.nodes.get_mut(&msg.id) {
                existing.parent = parent_id;
                existing.message = msg.clone();
                if let Some(cid) = next_id {
                    if !existing.children.contains(&cid) {
                        existing.children.push(cid);
                    }
                } else {
                    existing.children.clear();
                }
            } else {
                let children = next_id.into_iter().collect();
                let node = MessageNode {
                    id: msg.id.clone(),
                    parent: parent_id,
                    children,
                    message: msg.clone(),
                    branch_id: branch_id.clone(),
                    created_at: now,
                    attachments: Vec::new(),
                    resolved_content_parts: Vec::new(),
                    tool_timings: Vec::new(),
                    execution_status: Some(TurnExecutionStatus::Completed),
                    checkpoint_id: msg.meta.checkpoint_id.clone(),
                    model_binding: None,
                };
                self.nodes.insert(msg.id.clone(), node);
            }
        }
        if let Some(first) = compacted.first() {
            self.root = Some(first.id.clone());
        }
        if let Some(last) = compacted.last() {
            self.cursor = Some(last.id.clone());
        }
        self.updated_at = now;
    }
}
impl ChatApp {
    /// Returns the canonical list of slash commands supported by `ChatApp` (`L78.A.1`).
    #[must_use]
    pub const fn supported_slash_commands() -> &'static [&'static str] {
        flm_agent::commands::SlashCommand::all_names()
    }
    /// Returns the canonical slash command descriptors supported by `ChatApp` (`L78.A.1`).
    #[must_use]
    pub const fn supported_slash_command_descriptors()
    -> &'static [flm_agent::commands::SlashCommandDescriptor] {
        flm_agent::commands::ALL_SLASH_COMMAND_DESCRIPTORS
    }
    /// Saves a mutated [`ConversationTree`] and accompanying event records to the store.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the persistence actor fails.
    pub async fn save_tree(
        &self,
        conv_id: &ConversationId,
        mut tree: ConversationTree,
        events: Vec<ChatEventRecord>,
    ) -> Result<(), ChatError> {
        let cancelled = self.cancel_speculative_prefill(conv_id);
        tracing::trace!(conv_id = %conv_id, cancelled, "cancelled speculative prefill before save_tree");
        self.inner
            .runtime_persistence
            .sync_tree_metadata_on_save(&mut tree);
        self.inner.sync_tree_to_mailbox_hub(&tree);
        if self.is_conversation_ephemeral(conv_id) {
            let summary = tree.summary();
            self.inner.save_ephemeral_tree(conv_id, tree);
            let _sum = self.inner.replace_and_broadcast_ephemeral_summary(summary);
            return Ok(());
        }
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::SaveConversation {
                id: conv_id.clone(),
                tree: Box::new(tree),
                events,
                reply,
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        Ok(())
    }
    /// # Errors
    /// Returns [`ChatError`] if the command is unrecognized, missing required arguments, or fails.
    pub async fn execute_slash_command(
        &self,
        conv_id: &ConversationId,
        cmd_str: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let trimmed_cmd = cmd_str.trim();
        if let Some(outcome) = self
            .try_execute_handoff_or_answer_slash_command(conv_id, cmd_str)
            .await?
        {
            return Ok(outcome);
        }
        if let Some((group, outcome)) = self
            .handle_ensemble_or_split_slash_command(conv_id, cmd_str)
            .await?
        {
            tracing::debug!(turn_id = %group.turn_id, "executed ensemble or split slash command");
            return Ok(outcome);
        }
        if let Some(res) = self.handle_provider_slash_command(cmd_str) {
            return res;
        }
        match flm_agent::commands::SlashCommand::parse(cmd_str) {
            Ok(parsed) => {
                self.execute_parsed_slash_command(conv_id, parsed, cmd_str)
                    .await
            }
            Err(err @ flm_agent::commands::SlashCommandError::Unknown { .. }) => {
                if let Some(skill_outcome) = self.try_execute_skill_slash_command(cmd_str).await? {
                    return Ok(skill_outcome);
                }
                if let Some(custom_outcome) = self
                    .try_execute_custom_markdown_slash_command(trimmed_cmd)
                    .await?
                {
                    return Ok(custom_outcome);
                }
                Err(ChatError::Internal {
                    details: err.to_string(),
                })
            }
            Err(err) => Err(ChatError::Internal {
                details: err.to_string(),
            }),
        }
    }
    /// Dispatches a strongly-typed [`flm_agent::commands::SlashCommand`] with an exhaustive match.
    ///
    /// # Errors
    /// Returns [`ChatError`] if executing the command fails.
    pub async fn execute_parsed_slash_command(
        &self,
        conv_id: &ConversationId,
        parsed: flm_agent::commands::SlashCommand,
        raw_cmd_str: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        use flm_agent::commands::SlashCommand;
        match parsed {
            SlashCommand::New => self.handle_new_command().await,
            SlashCommand::Think { mode } => self.handle_think_command(conv_id, mode).await,
            SlashCommand::Agent { enabled } => self.handle_agent_command(conv_id, enabled).await,
            SlashCommand::Plan { mode, approve } => {
                self.handle_plan_command(conv_id, mode, approve).await
            }
            SlashCommand::Goal { description } => self.handle_goal_command(conv_id, &description),
            SlashCommand::Schedule { cron } => self.handle_schedule_command(conv_id, &cron),
            SlashCommand::Btw { question } => self.execute_btw_query(conv_id, question).await,
            SlashCommand::Side { initial_prompt } => {
                self.execute_side_command(conv_id, initial_prompt).await
            }
            SlashCommand::Branch { branch_name } => {
                self.inner
                    .speculative_prefill
                    .cancel_speculative_prefill(conv_id);
                self.execute_branch_command(conv_id, branch_name).await
            }
            SlashCommand::Fork { initial_prompt } => {
                self.inner
                    .speculative_prefill
                    .cancel_speculative_prefill(conv_id);
                self.execute_fork_command(conv_id, initial_prompt).await
            }
            SlashCommand::Advisor { cmd } => self.execute_advisor_command(conv_id, cmd).await,
            SlashCommand::Agents => self.handle_agents_command().await,
            SlashCommand::Attach { id } => self.handle_attach_command(&id).await,
            SlashCommand::Steer { id, directive } => {
                self.handle_steer_command(conv_id, &id, &directive).await
            }
            SlashCommand::Tools => Ok(self.handle_tools_command()),
            SlashCommand::Stats => self.handle_stats_command(conv_id).await,
            SlashCommand::Context { subcommand } => {
                self.handle_context_command(Some(conv_id), subcommand.as_deref())
                    .await
            }
            SlashCommand::Compact { .. } => {
                let parts: Vec<&str> = raw_cmd_str.split_whitespace().collect();
                self.handle_compact_command(conv_id, &parts).await
            }
            SlashCommand::Bookmark { .. } => {
                let trimmed = raw_cmd_str.trim();
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                self.handle_bookmark_command(conv_id, trimmed, &parts).await
            }
            SlashCommand::Files { .. } | SlashCommand::Ledger { .. } => {
                Ok(self.handle_file_ledger_slash_command(raw_cmd_str.trim()))
            }
            SlashCommand::Prompts => self.handle_prompts_command(conv_id).await,
            SlashCommand::Undo => self.handle_undo_command(conv_id).await,
            SlashCommand::Redo => self.handle_redo_command(conv_id).await,
            SlashCommand::Rewind { turns, mode } => {
                self.inner
                    .speculative_prefill
                    .cancel_speculative_prefill(conv_id);
                self.handle_rewind_command(conv_id, turns, mode).await
            }
            SlashCommand::Clear => self.handle_clear_command(conv_id).await,
            SlashCommand::Cost => self.handle_cost_command(conv_id).await,
            SlashCommand::CreateSkill {
                skill_name,
                summary,
            } => self.handle_create_skill_command(&skill_name, summary.as_deref()),
            SlashCommand::Doctor { deep } => self.handle_doctor_command(deep).await,
            SlashCommand::Effort { level } => self.handle_effort_command(conv_id, level).await,
            SlashCommand::Insights { html } => self.handle_insights_command(html).await,
            SlashCommand::Loop { raw_args } => self.handle_loop_command(conv_id, &raw_args).await,
            SlashCommand::Plugin { subcommand } => {
                self.handle_plugin_command(subcommand.as_deref())
            }
            SlashCommand::Recap => self.handle_recap_command(conv_id).await,
            SlashCommand::RemoteControl { action } => {
                self.handle_remote_control_command(conv_id, action.as_deref())
                    .await
            }
            SlashCommand::Retro => self.handle_retro_command(conv_id).await,
            SlashCommand::Mcp { subcommand } => {
                if subcommand
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case("reload"))
                {
                    let reloaded = self.reload_mcp_servers().await?;
                    tracing::debug!(count = reloaded.len(), "reloaded MCP servers");
                }
                Ok(self.handle_mcp_command())
            }
            SlashCommand::Worktree { .. } => self.handle_worktree_slash_command(raw_cmd_str.trim()),
            SlashCommand::Diff { path } => self.handle_diff_command(path.as_deref()),
            SlashCommand::Review { scope, auto_fix } => {
                self.handle_parsed_review_command(conv_id, scope, auto_fix)
                    .await
            }
            SlashCommand::SecurityReview { base_ref } => {
                self.handle_security_review_command(base_ref.as_deref())
            }
            SlashCommand::Simplify { target } => {
                self.handle_simplify_command(conv_id, target.as_deref())
                    .await
            }
            SlashCommand::Verify { recipe, save_skill } => {
                self.handle_verify_command(recipe.as_deref(), save_skill)
                    .await
            }
            SlashCommand::Model { name } => self.handle_model_command(conv_id, name).await,
            SlashCommand::Preset { name } => self.handle_preset_command(conv_id, name).await,
            SlashCommand::Remote { url } => Ok(SlashCommandOutcome::RemoteConfigured { url }),
            SlashCommand::Approve => self.handle_approve_command().await,
            SlashCommand::Batch { instruction } => Self::handle_batch_command(&instruction),
            SlashCommand::Cancel { run_id } => self.handle_cancel_command(&run_id).await,
            SlashCommand::Copy { response_index } => {
                self.handle_copy_command(conv_id, response_index).await
            }
            SlashCommand::Export { format, filename } => {
                self.handle_export_command(conv_id, &format, filename.as_deref())
                    .await
            }
            SlashCommand::FewerPermissionPrompts => {
                self.handle_fewer_permission_prompts_command().await
            }
            SlashCommand::Grant {
                run_id,
                extra_tokens,
            } => self.handle_grant_command(&run_id, extra_tokens).await,
            SlashCommand::Init => Ok(self.handle_init_command()),
            SlashCommand::Memory {
                subcommand,
                content,
            } => Ok(self
                .handle_memory_command(subcommand, content.as_deref())
                .await),
            SlashCommand::Permissions { profile } => {
                Ok(self.handle_permissions_command(profile.as_deref()).await)
            }
            SlashCommand::Ps => Ok(self.handle_ps_command()),
            SlashCommand::Recover { path } => self.handle_recover_command(path.as_deref()).await,
            SlashCommand::ReloadSkills => Ok(self.handle_reload_skills_command()),
            SlashCommand::SkillDoctor => Ok(self.handle_skill_doctor_command()),
            SlashCommand::Skills => Ok(self.handle_skills_command()),
            SlashCommand::Stop { target } => Ok(self.handle_stop_command(target.as_deref()).await),
            SlashCommand::Exit => Ok(SlashCommandOutcome::Exit),
            SlashCommand::Help => Self::handle_help_command(),
        }
    }

    async fn handle_parsed_review_command(
        &self,
        conv_id: &ConversationId,
        scope: Option<String>,
        auto_fix: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut review_args_str = String::new();
        if let Some(s) = scope {
            review_args_str.push_str(&s);
        }
        if auto_fix && !review_args_str.split_whitespace().any(|t| t == "--fix") {
            if !review_args_str.is_empty() {
                review_args_str.push(' ');
            }
            review_args_str.push_str("--fix");
        }
        self.handle_review_command_with_args(conv_id, &review_args_str)
            .await
    }

    async fn handle_recover_command(
        &self,
        raw_path: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let extra = raw_path
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::Path::new);
        let rep = self.recover_all_storage_and_configs(extra).await?;
        Ok(SlashCommandOutcome::Message(format!(
            "Recovered {} conversations ({} messages, {} events, {} checkpoints, {} config keys salvaged across {} inspected files).",
            rep.conversations_recovered,
            rep.messages_recovered,
            rep.events_recovered,
            rep.checkpoints_recovered,
            rep.config_keys_salvaged.len(),
            rep.inspected_files.len()
        )))
    }
    async fn handle_new_command(&self) -> Result<SlashCommandOutcome, ChatError> {
        let new_id = self.create(crate::types::PresetId::assistant()).await?;
        Ok(SlashCommandOutcome::Message(format!(
            "Started new conversation `{new_id}`."
        )))
    }
    async fn handle_think_command(
        &self,
        conv_id: &ConversationId,
        parsed_mode: flm_agent::commands::SlashThinkingMode,
    ) -> Result<SlashCommandOutcome, ChatError> {
        use flm_agent::commands::SlashThinkingMode;
        let mode = match parsed_mode {
            SlashThinkingMode::On => ThinkingMode::On,
            SlashThinkingMode::Off => ThinkingMode::Off,
            SlashThinkingMode::Auto => ThinkingMode::Auto,
            SlashThinkingMode::Compact => ThinkingMode::Compact,
        };
        let thinking_enabled = matches!(
            mode,
            ThinkingMode::On | ThinkingMode::Compact | ThinkingMode::Auto
        );
        let mut conv = self.get_conversation(conv_id).await?;
        {
            let mut guard = self.inner.presets.write().await;
            let mut preset = guard
                .get(&conv.preset)
                .cloned()
                .unwrap_or_else(crate::presets::Preset::default_assistant);
            preset.thinking_enabled = thinking_enabled;
            preset.thinking_mode = mode;
            guard.register(preset);
        }
        let turn_idx = conv.nodes.len();
        let active_msgs = conv.active_messages();
        let resolved_mode = match mode {
            ThinkingMode::On | ThinkingMode::Compact => Some(true),
            ThinkingMode::Off => Some(false),
            ThinkingMode::Auto => active_msgs
                .iter()
                .any(|m| m.role == Role::User)
                .then(|| crate::turn_prompt::should_auto_think_locally(&active_msgs, false)),
        };
        if let Some(resolved) = resolved_mode {
            crate::turn_prompt::set_conversation_thinking_mode(self, conv_id, resolved, turn_idx);
        } else {
            match self.inner.runtime_persistence.thinking_resolutions.write() {
                Ok(mut guard) => {
                    guard.remove(conv_id);
                }
                Err(poisoned) => {
                    poisoned.into_inner().remove(conv_id);
                }
            }
            conv.set_thinking_resolution(None);
        }
        self.save_tree(conv_id, conv, Vec::new()).await?;
        Ok(SlashCommandOutcome::ThinkingChanged { mode })
    }
    async fn handle_agent_command(
        &self,
        conv_id: &ConversationId,
        enabled: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let definitions = self.inner.tools().llm_definitions();
        {
            let mut guard = self.inner.presets.write().await;
            let mut preset = guard
                .get(&conv.preset)
                .cloned()
                .unwrap_or_else(crate::presets::Preset::default_assistant);
            if enabled {
                if preset.enabled_tools.is_empty() {
                    preset.enabled_tools = definitions
                        .iter()
                        .map(|d| flm_agent::ToolName::new(d.name.clone()))
                        .collect();
                }
            } else {
                preset.enabled_tools.clear();
            }
            guard.register(preset);
        }
        if enabled {
            let next_turn = conv
                .active_messages()
                .iter()
                .filter(|m| m.role == Role::User)
                .count()
                .saturating_add(1);
            for spec in self.inner.tools().specs_slice() {
                crate::turn_prompt::enable_conversation_tool(
                    self,
                    conv_id,
                    spec.clone(),
                    next_turn,
                );
            }
            self.save_tree(conv_id, conv, Vec::new()).await?;
        }
        Ok(SlashCommandOutcome::AgentModeChanged { enabled })
    }
    async fn handle_plan_command(
        &self,
        conv_id: &ConversationId,
        mode: bool,
        approve: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        if approve {
            let (mut current_mode, removed_plan) = {
                let modes = self
                    .inner
                    .runtime_persistence
                    .execution_modes
                    .read()
                    .map_err(|err| ChatError::Internal {
                        details: format!("execution_modes lock poisoned: {err}"),
                    })?;
                let mut plans = self
                    .inner
                    .runtime_persistence
                    .active_plans
                    .write()
                    .map_err(|err| ChatError::Internal {
                        details: format!("active_plans lock poisoned: {err}"),
                    })?;
                (
                    modes
                        .get(conv_id)
                        .copied()
                        .unwrap_or(crate::plan_mode::SessionExecutionMode::Standard),
                    plans.remove(conv_id),
                )
            };
            if let Some(plan) = removed_plan {
                let conv = self.get_conversation(conv_id).await?;
                let turn_count = u32::try_from(conv.active_messages().len()).unwrap_or(0);
                let approved = crate::plan_mode::approve_plan(
                    &mut current_mode,
                    &plan,
                    &self.inner.bookmarks,
                    turn_count,
                )?;
                tracing::debug!(bookmark_id = %approved.0.id, "approved active plan");
            }
            {
                let mut modes = self
                    .inner
                    .runtime_persistence
                    .execution_modes
                    .write()
                    .map_err(|err| ChatError::Internal {
                        details: format!("execution_modes lock poisoned: {err}"),
                    })?;
                modes.insert(
                    conv_id.clone(),
                    crate::plan_mode::SessionExecutionMode::Standard,
                );
            }
            Ok(SlashCommandOutcome::PlanModeChanged {
                enabled: false,
                approved: true,
            })
        } else {
            let target_mode = if mode {
                crate::plan_mode::SessionExecutionMode::PlanReadOnly
            } else {
                crate::plan_mode::SessionExecutionMode::Standard
            };
            {
                let mut modes = self
                    .inner
                    .runtime_persistence
                    .execution_modes
                    .write()
                    .map_err(|err| ChatError::Internal {
                        details: format!("execution_modes lock poisoned: {err}"),
                    })?;
                modes.insert(conv_id.clone(), target_mode);
            }
            Ok(SlashCommandOutcome::PlanModeChanged {
                enabled: mode,
                approved: false,
            })
        }
    }
    fn handle_goal_command(
        &self,
        conv_id: &ConversationId,
        description: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let cmd = crate::goal_loop::parse_goal_command(description)?;
        let msg = {
            let mut goals = self
                .inner
                .runtime_persistence
                .active_goals
                .write()
                .map_err(|err| ChatError::Internal {
                    details: format!("active_goals lock poisoned: {err}"),
                })?;
            let mut state = goals.remove(conv_id);
            let msg = crate::goal_loop::apply_goal_command(&mut state, cmd)?;
            if let Some(s) = state {
                goals.insert(conv_id.clone(), s);
            }
            msg
        };
        Ok(SlashCommandOutcome::Message(msg))
    }
    async fn handle_agents_command(&self) -> Result<SlashCommandOutcome, ChatError> {
        let snapshots = self.inner.run_registry.list_snapshots().await;
        let runs: Vec<String> = snapshots
            .into_iter()
            .map(|snap| {
                format!(
                    "`{}` ({}) — {:?}",
                    snap.id.as_str(),
                    snap.spec.model.model,
                    snap.status
                )
            })
            .collect();
        Ok(SlashCommandOutcome::RunList { runs })
    }
    async fn handle_attach_command(&self, id: &str) -> Result<SlashCommandOutcome, ChatError> {
        let run_id = crate::run::RunId::new(id);
        if let Some(snap) = self.inner.run_registry.get_snapshot(&run_id).await {
            tracing::info!(run_id = %id, status = ?snap.status, "attached to run in registry");
        } else {
            tracing::debug!(run_id = %id, "attached to run (unregistered snapshot)");
        }
        Ok(SlashCommandOutcome::Attached {
            run_id: id.to_owned(),
        })
    }
    async fn handle_steer_command(
        &self,
        conv_id: &ConversationId,
        id: &str,
        directive: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let (mode, target_id_or_conv) = match id {
            "interrupt" | "--interrupt" => (crate::turn_control::SteerMode::Interrupt, None),
            "after-tool" | "--after-tool" | "after" => {
                (crate::turn_control::SteerMode::AfterCurrentTool, None)
            }
            "next" | "--next" | "next-turn" | "--next-turn" => {
                (crate::turn_control::SteerMode::NextTurn, None)
            }
            other => (
                crate::turn_control::SteerMode::AfterCurrentTool,
                Some(other),
            ),
        };
        let target_conv = if let Some(target_id) = target_id_or_conv {
            let run_id = crate::run::RunId::new(target_id);
            if let Some(snap) = self.inner.run_registry.get_snapshot(&run_id).await {
                snap.spec.conversation
            } else {
                conv_id.clone()
            }
        } else {
            conv_id.clone()
        };
        self.steer(target_conv, directive.to_owned(), mode).await?;
        Ok(SlashCommandOutcome::Steered {
            run_id: id.to_owned(),
        })
    }
    fn handle_tools_command(&self) -> SlashCommandOutcome {
        let tools: Vec<String> = self
            .inner
            .tools()
            .llm_definitions()
            .into_iter()
            .map(|def| {
                let descriptor = flm_agent::names::ALL_BUILTIN_TOOL_DESCRIPTORS
                    .iter()
                    .find(|d| d.wire_name == def.name);
                if let Some(desc) = descriptor {
                    format!(
                        "{} (`{}`) — {}",
                        desc.display_name, desc.wire_name, desc.description
                    )
                } else {
                    let first_line = def
                        .description
                        .lines()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or(&def.description)
                        .trim();
                    format!("**`{}`** — {}", def.name, first_line)
                }
            })
            .collect();
        SlashCommandOutcome::ToolList { tools }
    }
    async fn handle_stats_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let msgs = conv.active_messages();
        let user_turns = msgs.iter().filter(|m| m.role == Role::User).count();
        let assistant_turns = msgs.iter().filter(|m| m.role == Role::Assistant).count();
        let total_chars: usize =
            msgs.iter()
                .map(|m| {
                    m.content
                        .iter()
                        .map(|p| match p {
                            flm_agent::ContentPart::Text(t)
                            | flm_agent::ContentPart::Reasoning(t) => t.len(),
                            _ => 0,
                        })
                        .sum::<usize>()
                })
                .sum();
        let summary = format!(
            "### Session Status\n- Total Messages: {}\n- User Turns: {}\n- Assistant Turns: {}\n- Total Characters: {}\n- Active Bookmarks: {}\n- Active Backend: `{}`",
            msgs.len(),
            user_turns,
            assistant_turns,
            total_chars,
            self.inner.bookmarks.len(),
            self.inner.backend.caps().execution_path.as_str()
        );
        Ok(SlashCommandOutcome::Stats { summary })
    }
    async fn handle_prompts_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        Ok(SlashCommandOutcome::Message(format_prompts_table(
            &conv.list_human_prompt_anchors(),
        )))
    }
    async fn handle_undo_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let outcome = self.undo_turn_with_vcs(conv_id).await?;
        Ok(SlashCommandOutcome::Undone {
            message_count: outcome.message_count.max(1),
        })
    }
    async fn handle_redo_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let outcome = self.redo_turn_with_vcs(conv_id).await?;
        Ok(SlashCommandOutcome::Message(outcome.format_message()))
    }
    async fn handle_clear_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        self.prepare_conversation_for_rollback(conv_id, true).await;
        let mut tree = self.get_conversation(conv_id).await?;
        if let Some(root_id) = &tree.root {
            tree.nodes.retain(|k, _| k == root_id);
            if let Some(root_node) = tree.nodes.get_mut(root_id) {
                root_node.children.clear();
            }
            tree.cursor = Some(root_id.clone());
        } else {
            tree.nodes.clear();
            tree.cursor = None;
        }
        tree.updated_at = current_timestamp_secs();
        self.save_tree(conv_id, tree, Vec::new()).await?;
        Ok(SlashCommandOutcome::Clear)
    }
    fn handle_mcp_command(&self) -> SlashCommandOutcome {
        let mut servers: Vec<String> = match self.inner.config_service.snapshot() {
            Ok(snap) => snap
                .config
                .mcp
                .servers
                .iter()
                .map(|(id, server)| {
                    let status = if server.enabled {
                        "enabled"
                    } else {
                        "disabled"
                    };
                    let transport_info = match &server.transport {
                        flm_config::mcp::McpTransportConfig::Stdio { command, .. } => {
                            format!("stdio ({command})")
                        }
                        flm_config::mcp::McpTransportConfig::Http { url, .. } => {
                            format!("http ({url})")
                        }
                    };
                    format!("**`{id}`** ({transport_info}) — {status}")
                })
                .collect(),
            Err(err) => {
                tracing::warn!("failed reading config snapshot for /mcp: {err}");
                Vec::new()
            }
        };
        let mgr = self
            .inner
            .subsystems
            .mcp_manager
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        for live_summary in mgr.server_summaries() {
            if !servers.contains(&live_summary) {
                servers.push(live_summary);
            }
        }
        drop(mgr);
        SlashCommandOutcome::Mcp { servers }
    }
    async fn handle_preset_command(
        &self,
        conv_id: &ConversationId,
        name: Option<String>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut tree = self.get_conversation(conv_id).await?;
        let active_name =
            if let Some(trimmed) = name.map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()) {
                tree.preset = crate::types::PresetId::new(trimmed.clone());
                self.save_tree(conv_id, tree, Vec::new()).await?;
                trimmed
            } else {
                tree.preset.as_str().to_owned()
            };
        Ok(SlashCommandOutcome::Message(format!(
            "Active preset: `{active_name}`."
        )))
    }
    fn handle_diff_command(&self, path: Option<&str>) -> Result<SlashCommandOutcome, ChatError> {
        let dir = self.workdir();
        if !dir.exists() {
            return Ok(SlashCommandOutcome::Diff {
                diff: format!("No changes in directory: {}", dir.display()),
            });
        }
        let mut cmd = std::process::Command::new("git");
        cmd.arg("diff");
        if let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) {
            cmd.args(["--", p]);
        }
        let output = cmd
            .current_dir(&dir)
            .output()
            .map_err(|e| ChatError::Internal {
                details: format!("Failed to run git diff: {e}"),
            })?;
        let out_str = String::from_utf8_lossy(&output.stdout).to_string();
        let diff_summary = if out_str.trim().is_empty() {
            format!("No changes in directory: {}", dir.display())
        } else {
            out_str
        };
        Ok(SlashCommandOutcome::Diff { diff: diff_summary })
    }
}

mod slash_commands_tail;
