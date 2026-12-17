//! Submodule `slash_commands_tail` extracted from `slash_commands.rs` (`L113.B`).

pub(super) use super::*;

impl ChatApp {
    pub(crate) async fn handle_compact_command(
        &self,
        conv_id: &ConversationId,
        parts: &[&str],
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut conv = self.get_conversation(conv_id).await?;
        let mut msgs = conv.active_messages();
        let all_tool_specs = self.inner.tools().tool_specs();
        let raw_tail = parts.get(1..).map_or_else(String::new, |s| s.join(" "));
        let compact_req = flm_agent::parse_compact_command_args(&raw_tail);
        let budget_cfg =
            flm_agent::ContextBudgetConfig::from_backend_caps(self.inner.backend.caps(), None, 256);
        let compactor = self
            .resolve_explicit_or_best_compaction_backend(compact_req.compactor_model.as_deref())?;
        let planner = flm_agent::ContextPlanner::new(
            budget_cfg,
            std::sync::Arc::new(flm_agent::BackendTokenCounter::new(std::sync::Arc::clone(
                &self.inner.backend,
            ))),
        )
        .with_compaction_backend(std::sync::Arc::clone(&compactor));
        let full_bd = planner.compute_breakdown(&msgs, &all_tool_specs);
        let tool_specs: &[flm_agent::ToolSpec] =
            if full_bd.system_tokens.saturating_add(full_bd.tools_tokens)
                >= full_bd.available_tokens
            {
                &[]
            } else {
                &all_tool_specs
            };

        let (compacted_msgs, event) =
            if compact_req.compactor_model.is_some() || compact_req.focus_instructions.is_some() {
                let ev = planner
                    .compact_with_request_and_backend(
                        &mut msgs,
                        tool_specs,
                        &self.inner.bookmarks,
                        &compact_req,
                        compactor.as_ref(),
                    )
                    .await;
                (msgs, ev)
            } else {
                let mode = flm_agent::CompactionStageMode::from_mode_and_args(
                    parts.get(1).copied().unwrap_or("auto"),
                    parts.get(2..).unwrap_or(&[]),
                );
                let options = flm_agent::OnDemandCompactionOptions {
                    mode,
                    target_utilization_pct: None,
                };
                planner.compact_on_demand(&msgs, tool_specs, Some(&self.inner.bookmarks), &options)
            };
        conv.apply_compacted_messages(&compacted_msgs);
        let summary_id = event
            .summary_message_id
            .clone()
            .unwrap_or_else(|| MessageId::new("summary_node"));
        let chat_ev = ChatEvent::ContextCompacted {
            before_tokens: event.before_tokens,
            after_tokens: event.after_tokens,
            evicted_turns: event.evicted_turns,
            removed_messages: event.removed_messages,
            preserved_bookmarks_count: event.preserved_bookmarks_count,
            preserved_user_prompts_count: event.preserved_user_prompts_count,
            summary_preview: event.summary_preview.clone(),
            summary: summary_id,
        };
        self.inner
            .last_compaction_events
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(conv_id.clone(), chat_ev.clone());
        if let Err(err) = self.inner.event_tx.send(chat_ev.clone()) {
            tracing::trace!("no active ChatApp event subscribers for ContextCompacted: {err}");
        }
        let active_count = self.inner.active_turns.lock().await.len();
        let reclaimed_bytes = u64::from(event.before_tokens.saturating_sub(event.after_tokens))
            .saturating_mul(crate::stats::StatsTracker::KV_BYTES_PER_COMPACTED_TOKEN);
        let frame = self
            .inner
            .stats_tracker
            .record_compaction(reclaimed_bytes, event.after_tokens, active_count, 0)
            .await;
        self.inner.stats.emit(frame);
        let event_record = ChatEventRecord::new(conv_id.clone(), None, chat_ev.clone());
        conv.last_applied_event_id = Some(event_record.id.clone());
        self.save_tree(conv_id, conv, vec![event_record]).await?;
        let banner = chat_ev
            .format_cli_compaction_box()
            .unwrap_or_else(|| event.format_cli_banner());
        Ok(SlashCommandOutcome::Message(banner))
    }

    pub(crate) async fn handle_review_command_with_args(
        &self,
        conv_id: &ConversationId,
        raw_args: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        for tok in raw_args.split_whitespace() {
            let trimmed_tok = tok.trim();
            if let Some(b) = trimmed_tok.strip_prefix("branch:")
                && b.trim().starts_with('-')
            {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /review branch ref '{b}': leading '-' git flags are forbidden"
                    ),
                });
            }
            if let Some(c) = trimmed_tok.strip_prefix("commit:")
                && c.trim().starts_with('-')
            {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /review commit sha '{c}': leading '-' git flags are forbidden"
                    ),
                });
            }
        }
        let conv = self.get_conversation(conv_id).await?;
        let msgs = conv.active_messages();
        let review_args = crate::review::ReviewCommandArgs::parse(raw_args);
        let dir = self.workdir();
        let (mut workspace_files, effective_diff) =
            Self::collect_workspace_review_diff(&dir, &review_args, &msgs);
        let llm_text = self
            .try_generate_backend_snippet(
                "You are a senior Rust & systems code reviewer. Provide concise, file:line-grounded findings.",
                &format!(
                    "Review scope `{:?}` across {} workspace file(s):\n{}",
                    review_args.scope,
                    workspace_files.len(),
                    effective_diff.chars().take(2048).collect::<String>()
                ),
            )
            .await;
        let report = crate::review::run_model_driven_review(
            &review_args,
            &effective_diff,
            llm_text.as_deref(),
            &mut workspace_files,
        );
        if review_args.fix
            && !report.findings.is_empty()
            && dir.exists()
            && let Err(err) = crate::review::apply_review_fixes_to_disk(&dir, &report.findings)
        {
            if matches!(err, ChatError::InvalidArgument { .. }) {
                return Err(err);
            }
            tracing::debug!(error = %err, "apply_review_fixes_to_disk skipped in /review");
        }
        let mut feedback = crate::review::analyze_review_diff(&effective_diff, msgs.len());
        if !workspace_files.is_empty() {
            let mut file_names: Vec<&str> = workspace_files.keys().map(String::as_str).collect();
            file_names.sort_unstable();
            feedback.push_str("\n- **Workspace Files Inspected (");
            feedback.push_str(&file_names.len().to_string());
            feedback.push_str(")**: `");
            feedback.push_str(&file_names.join("`, `"));
            feedback.push('`');
        }
        if !report.findings.is_empty() {
            feedback.push_str("\n\n#### Line-Anchored Review Findings");
            for f in &report.findings {
                use std::fmt::Write as _;
                if let Err(err) = write!(
                    feedback,
                    "\n- **[`{}`]** (`{:?}` / `{:?}`): {}",
                    f.file_line_anchor(),
                    f.severity,
                    f.category,
                    f.message
                ) {
                    tracing::debug!(error = %err, "formatting review finding failed");
                }
            }
        }
        if let Some(commentary) = llm_text.filter(|s| !s.trim().is_empty()) {
            feedback.push_str("\n- **Model Critique**: ");
            feedback.push_str(commentary.trim());
        }
        Ok(SlashCommandOutcome::Review { feedback })
    }
    pub(super) async fn handle_rewind_command(
        &self,
        conv_id: &ConversationId,
        turns: usize,
        parsed_mode: flm_agent::commands::RewindMode,
    ) -> Result<SlashCommandOutcome, ChatError> {
        self.prepare_conversation_for_rollback(conv_id, false).await;
        let mut tree = self.get_conversation(conv_id).await?;
        let workdir = self.workdir();
        let chat_mode = crate::rewind::RewindMode::from(parsed_mode);
        let restores_code = matches!(
            chat_mode,
            crate::rewind::RewindMode::Both
                | crate::rewind::RewindMode::CodeAndConversation
                | crate::rewind::RewindMode::CodeOnly
        );
        let (target_cursor_opt, stepped_nodes) =
            tree.step_cursor_back_turns(tree.cursor.as_ref(), turns);
        tracing::trace!(
            turns,
            stepped = stepped_nodes,
            "stepped cursor back for /rewind"
        );
        let outcome = {
            let mut cp_store = self
                .inner
                .runtime_persistence
                .checkpoint_store
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let res = if tree.nodes.is_empty() {
                let root_id = tree.append_user_message("session root".to_owned(), Vec::new())?;
                let root_cp = crate::rewind::ensure_pre_mutation_checkpoint(
                    &mut tree,
                    &root_id,
                    "file_write",
                    &workdir,
                    &mut cp_store,
                )?;
                tracing::debug!(checkpoint_id = ?root_cp, "created pre-mutation root checkpoint for /rewind");
                crate::rewind::execute_rewind(
                    &mut tree,
                    &root_id,
                    chat_mode.clone(),
                    &workdir,
                    &cp_store,
                    Some(&self.inner.bookmarks),
                )?
            } else if let Some(ref target_node_id) = target_cursor_opt {
                crate::rewind::execute_rewind(
                    &mut tree,
                    target_node_id,
                    chat_mode.clone(),
                    &workdir,
                    &cp_store,
                    Some(&self.inner.bookmarks),
                )?
            } else {
                crate::rewind::execute_rewind_to_root(
                    &mut tree,
                    chat_mode.clone(),
                    &workdir,
                    &cp_store,
                    Some(&self.inner.bookmarks),
                )?
            };
            drop(cp_store);
            res
        };
        if restores_code && outcome.restored_checkpoint_id.is_none() {
            if let Some(ref target_node_id) = target_cursor_opt {
                self.sync_workspace_to_node(&tree, target_node_id).await?;
            } else {
                let earliest_commit = with_conversation_redo_stack(conv_id, |stack| {
                    stack
                        .latest_diff_summary()
                        .map(|d| d.commit_before.0.clone())
                });
                if let Some(cid) = earliest_commit {
                    self.checkout_workspace_commit(&cid).await?;
                }
            }
        }
        self.save_tree(conv_id, tree, Vec::new()).await?;
        Ok(SlashCommandOutcome::Message(
            outcome.encode_outcome_markdown(turns),
        ))
    }
    pub(super) async fn handle_approve_command(&self) -> Result<SlashCommandOutcome, ChatError> {
        self.handle_approve_live_command().await
    }
    async fn append_slash_command_turn_to_tree(
        &self,
        conv: &ConversationId,
        input: crate::types::UserInput,
        turn_id: &crate::types::TurnId,
        response_md: &str,
        zero_usage: crate::types::Usage,
        zero_stats: crate::types::TurnStats,
    ) -> Result<MessageId, ChatError> {
        let mut tree = self.get_conversation(conv).await?;
        let target_model = self.resolve_target_model(&tree.preset).await;
        tree.append_user_message_with_store(
            input.text,
            input.attachments,
            Some(&self.inner.attachments),
        )?;
        let id = tree.append_assistant_placeholder(Some(target_model))?;
        let started_ev = ChatEvent::TurnStarted {
            turn: turn_id.clone(),
            message: id.clone(),
        };
        let delta_ev = ChatEvent::Delta {
            text: response_md.to_owned(),
        };
        let done_ev = ChatEvent::Done {
            reason: crate::types::FinishReason::Stop,
            usage: zero_usage,
            stats: zero_stats,
        };
        if let Err(err) = tree.apply_event_to_active_message(&delta_ev) {
            tracing::trace!(?err, "apply delta event");
        }
        if let Err(err) = tree.apply_event_to_active_message(&done_ev) {
            tracing::trace!(?err, "apply done event");
        }
        let events = vec![
            ChatEventRecord::new(conv.clone(), Some(turn_id.clone()), started_ev),
            ChatEventRecord::new(conv.clone(), Some(turn_id.clone()), delta_ev),
            ChatEventRecord::new(conv.clone(), Some(turn_id.clone()), done_ev),
        ];
        if let Err(err) = self.save_tree(conv, tree, events).await {
            tracing::trace!(?err, "save slash command turn tree");
        }
        Ok(id)
    }

    pub(crate) async fn execute_slash_command_turn(
        &self,
        conv: ConversationId,
        input: crate::types::UserInput,
    ) -> Result<crate::TurnStream, ChatError> {
        let cmd_text = input.text.trim().to_owned();
        let lower_cmd = cmd_text.to_ascii_lowercase();
        let is_cursor_mutating_cmd =
            lower_cmd == "/redo" || lower_cmd == "/rewind" || lower_cmd.starts_with("/rewind ");
        let (response_md, skips_tree_append) =
            match self.execute_slash_command(&conv, &cmd_text).await {
                Ok(outcome) => {
                    let skip = is_cursor_mutating_cmd
                        || matches!(
                            outcome,
                            SlashCommandOutcome::Clear
                                | SlashCommandOutcome::Undone { .. }
                                | SlashCommandOutcome::Branched { .. }
                                | SlashCommandOutcome::Forked { .. }
                        );
                    (outcome.to_display_markdown(), skip)
                }
                Err(err) => (format!("Slash command error: {err}"), false),
            };
        let turn_id = crate::types::TurnId::new(uuid::Uuid::new_v4().to_string());
        let zero_usage = crate::types::Usage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        };
        let zero_stats = crate::types::TurnStats {
            ttft_ms: 0.0,
            decode_tok_s: 0.0,
            total_duration_ms: 0.0,
            tool_call_count: 0,
            tokens_generated: 0,
            prompt_tokens: 0,
        };
        let asst_msg_id = if skips_tree_append {
            MessageId::new(format!("slash_{}", uuid::Uuid::new_v4()))
        } else {
            self.append_slash_command_turn_to_tree(
                &conv,
                input,
                &turn_id,
                &response_md,
                zero_usage,
                zero_stats,
            )
            .await?
        };
        let started_ev = ChatEvent::TurnStarted {
            turn: turn_id,
            message: asst_msg_id,
        };
        let delta_ev = ChatEvent::Delta { text: response_md };
        let done_ev = ChatEvent::Done {
            reason: crate::types::FinishReason::Stop,
            usage: zero_usage,
            stats: zero_stats,
        };
        let (stream_tx, stream_rx) = tokio::sync::mpsc::channel(SLASH_COMMAND_STREAM_CAPACITY);
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::Turn,
            async move {
                for ev in [started_ev, delta_ev, done_ev] {
                    if stream_tx.send(ev).await.is_err() {
                        return;
                    }
                }
            },
        );
        Ok(crate::TurnStream::new(stream_rx))
    }

    pub(crate) async fn try_execute_custom_markdown_slash_command(
        &self,
        trimmed_cmd: &str,
    ) -> Result<Option<SlashCommandOutcome>, ChatError> {
        let Some(without_slash) = trimmed_cmd.strip_prefix('/') else {
            return Ok(None);
        };
        let (cmd_name, raw_args) = match without_slash.split_once(char::is_whitespace) {
            Some((name, rest)) => (name.trim(), rest.trim()),
            None => (without_slash.trim(), ""),
        };
        if cmd_name.is_empty() {
            return Ok(None);
        }
        if cmd_name.eq_ignore_ascii_case("revert") {
            let target = raw_args.trim();
            if target.is_empty() {
                return Err(ChatError::InvalidArgument {
                    reason: "Usage: /revert <relative-file-path>".to_owned(),
                });
            }
            let restored = self.revert_workspace_file(target).await?;
            return Ok(Some(SlashCommandOutcome::Message(format!(
                "Reverted `{target}` ({} path(s) restored).",
                restored.len()
            ))));
        }
        let workspace_root = {
            let vcs_guard = self.inner.workspace_vcs.read().await;
            vcs_guard
                .as_ref()
                .and_then(|eng| eng.host_workspace_dir().map(std::path::Path::to_path_buf))
                .or_else(|| match self.inner.policy.try_read() {
                    Ok(p) => p.active_workspace.clone(),
                    Err(err) => {
                        tracing::debug!(error = %err, "policy read lock busy in slash_commands");
                        None
                    }
                })
                .unwrap_or_else(|| self.store_dir().to_path_buf())
        };
        let registry = CustomMarkdownCommandRegistry::discover(&workspace_root, None);
        let Some(template) = registry.get(cmd_name) else {
            return Ok(None);
        };
        let mut policy_snapshot = self.inner.policy.read().await.clone();
        if policy_snapshot.execution_mode == flm_config::SessionExecutionMode::Standard
            && policy_snapshot
                .ask
                .contains(&flm_agent::Permission::WriteLocal)
        {
            policy_snapshot.set_permission_class(
                flm_agent::Permission::WriteLocal,
                flm_agent::Decision::Approve,
            );
        }
        let safety_policy = CommandSafetyPolicy::with_agent_policy(policy_snapshot);
        let expanded =
            expand_custom_markdown_command(template, raw_args, &workspace_root, &safety_policy)?;
        Ok(Some(SlashCommandOutcome::Message(expanded.expanded_prompt)))
    }

    pub(super) async fn handle_cost_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let msgs = conv.active_messages();
        let (mut prompt_chars, mut completion_chars, mut prompt_msgs, mut completion_msgs) =
            (0usize, 0usize, 0usize, 0usize);
        for m in &msgs {
            let chars: usize = m
                .content
                .iter()
                .map(|p| match p {
                    flm_agent::ContentPart::Text(t) | flm_agent::ContentPart::Reasoning(t) => {
                        t.len()
                    }
                    _ => 0,
                })
                .sum();
            match m.role {
                Role::User | Role::System | Role::Tool => {
                    prompt_msgs += 1;
                    prompt_chars += chars;
                }
                Role::Assistant => {
                    completion_msgs += 1;
                    completion_chars += chars;
                }
            }
        }
        let est_prompt_tokens = prompt_chars.div_ceil(4);
        let est_completion_tokens = completion_chars.div_ceil(4);
        let est_total_tokens = est_prompt_tokens + est_completion_tokens;
        let spend = self.advisor_spend(conv_id).await?;
        let summary = format!(
            "### Cost Breakdown for `{conv_id}`\n- **Active Messages**: {} ({} prompt, {} completion)\n- **Prompt Characters**: {}\n- **Completion Characters**: {}\n- **Estimated Tokens**: ~{} (~{} prompt, ~{} completion)\n- **Logged Tokens**: {} ({} prompt, {} completion)\n- **Worker Tokens**: {} ({} prompt, {} completion)\n- **Advisor Tokens**: {} ({} consultations)\n- **Tool Calls**: {}",
            msgs.len(),
            prompt_msgs,
            completion_msgs,
            prompt_chars,
            completion_chars,
            est_total_tokens,
            est_prompt_tokens,
            est_completion_tokens,
            conv.stats.total_tokens,
            conv.stats.total_prompt_tokens,
            conv.stats.total_completion_tokens,
            spend.worker_total_tokens(),
            spend.worker_prompt_tokens,
            spend.worker_completion_tokens,
            spend.advisor_tokens,
            spend.advisor_consultations,
            conv.stats.total_tool_calls,
        );
        Ok(SlashCommandOutcome::Cost { summary })
    }

    /// Connect an [`flm_agent::mcp::McpServerTransport`], discover `tools/list`, and register `mcp__{server}__{tool}` into `ToolRegistry` (`L79.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if tool registration fails.
    /// Registers an MCP server transport and reloads bridged tools into the registry.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reloading MCP servers fails.
    pub async fn register_mcp_transport(
        &self,
        server_id: impl Into<String>,
        transport: Box<dyn flm_agent::mcp::McpServerTransport>,
    ) -> Result<Vec<String>, ChatError> {
        {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.set_consent_file_path(
                self.inner
                    .config
                    .store_dir
                    .join(flm_agent::mcp::MCP_CONSENT_FILENAME),
            );
            mgr.register_transport(server_id, transport);
        }
        self.reload_mcp_servers().await
    }

    /// Grants SHA-256 schema consent for a discovered MCP tool and syncs the registry.
    ///
    /// # Errors
    /// Returns [`ChatError`] if syncing MCP tools fails.
    pub fn grant_mcp_tool_consent_for_spec(
        &self,
        server_id: &str,
        spec: &flm_agent::mcp::McpToolSpec,
    ) -> Result<flm_agent::skills::ConsentRecord, ChatError> {
        let rec = {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.set_consent_file_path(
                self.inner
                    .config
                    .store_dir
                    .join(flm_agent::mcp::MCP_CONSENT_FILENAME),
            );
            mgr.grant_tool_consent_for_spec(server_id, spec, current_timestamp_secs())
        };
        self.sync_mcp_tools_into_registry()?;
        Ok(rec)
    }

    /// Synchronizes `[mcp].servers` from `mcp_cfg` into the live [`flm_agent::mcp::McpClientManager`],
    /// preserving unchanged connected transports, shutting down removed or modified transports,
    /// connecting newly configured enabled servers, and rebinding the live [`flm_agent::ToolRegistry`] (`P1-2`).
    pub async fn sync_mcp_servers_from_config(
        &self,
        mcp_cfg: &flm_config::mcp::McpConfig,
    ) -> Vec<flm_agent::mcp::McpServerStatus> {
        let stale_transports = {
            let mut mgr_guard = self
                .inner
                .subsystems
                .mcp_manager
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let old_configs = mgr_guard.configured_servers().clone();
            let old_statuses = mgr_guard.server_statuses();
            let mut preserved: Vec<(
                std::sync::Arc<dyn flm_agent::mcp::McpServerTransport>,
                Vec<flm_agent::mcp::McpToolSpec>,
            )> = Vec::new();
            let mut preserved_ids: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            for (sid, new_srv_cfg) in &mcp_cfg.servers {
                let still_enabled = mcp_cfg.enabled && new_srv_cfg.enabled;
                let unchanged = old_configs.get(sid) == Some(new_srv_cfg);
                let was_connected = old_statuses.iter().any(|st| {
                    st.server_id == *sid && st.state == flm_agent::mcp::McpServerState::Connected
                });
                if still_enabled
                    && unchanged
                    && was_connected
                    && let Some(transport) = mgr_guard.transport(sid)
                {
                    match mgr_guard.discover_tools(sid) {
                        Ok(tools) => {
                            preserved_ids.insert(sid.clone());
                            preserved.push((transport, tools));
                        }
                        Err(err) => {
                            tracing::debug!(
                                server_id = %sid,
                                error = %err,
                                "unable to preserve cached MCP tools; server will reconnect"
                            );
                        }
                    }
                }
            }
            let store_consent = self
                .inner
                .config
                .store_dir
                .join(flm_agent::mcp::MCP_CONSENT_FILENAME);
            let new_mgr = flm_agent::mcp::McpClientManager::from_mcp_config(mcp_cfg)
                .with_consent_file(&store_consent);
            let workdir_consent = self.workdir().join(flm_agent::mcp::MCP_CONSENT_FILENAME);
            if workdir_consent != store_consent
                && let Err(err) = new_mgr.load_consent_file(&workdir_consent)
            {
                tracing::warn!(
                    path = %workdir_consent.display(),
                    error = %err,
                    "failed merging workspace mcp_consent.json during MCP config sync"
                );
            }
            for (transport, tools) in preserved {
                new_mgr.attach_connected_server(transport, tools);
            }
            let prev_mgr = std::mem::replace(&mut *mgr_guard, new_mgr);
            drop(mgr_guard);
            let stale: Vec<std::sync::Arc<dyn flm_agent::mcp::McpServerTransport>> = prev_mgr
                .take_transports()
                .into_iter()
                .filter(|t| !preserved_ids.contains(t.server_id()))
                .collect();
            stale
        };

        for transport in stale_transports {
            if let Err(err) = transport.shutdown().await {
                tracing::warn!(
                    server_id = transport.server_id(),
                    error = %err,
                    "failed shutting down stale MCP transport during config sync"
                );
            }
        }

        let statuses = self.inner.subsystems.connect_configured_mcp_servers().await;
        if let Err(err) = self.rebind_mcp_tools_into_registry_and_preset().await {
            tracing::warn!(error = %err, "failed rebinding MCP tools after config sync");
        }
        statuses
    }

    pub(crate) async fn rebind_mcp_tools_into_registry_and_preset(
        &self,
    ) -> Result<Vec<String>, ChatError> {
        let mut new_reg = {
            let tools_ref = self.inner.tools();
            (*tools_ref).clone()
        };
        let existing_mcp_names: Vec<flm_agent::ToolName> = new_reg
            .tool_names()
            .into_iter()
            .filter(|tn| tn.as_str().starts_with(flm_agent::names::MCP_TOOL_PREFIX))
            .collect();
        let registered = {
            let mgr = self
                .inner
                .subsystems
                .mcp_manager
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            mgr.register_into_tool_registry(&mut new_reg)
                .map_err(|e| ChatError::Internal {
                    details: e.to_string(),
                })?
        };
        for old_name in existing_mcp_names {
            if !registered.iter().any(|r| r == old_name.as_str()) {
                let removed = new_reg.unregister(&old_name);
                tracing::debug!(
                    tool = %old_name,
                    removed = removed.is_some(),
                    "removed stale MCP tool from ToolRegistry"
                );
            }
        }
        self.inner
            .execution_context
            .subagent_supervisor
            .set_parent_registry(new_reg.clone());
        {
            let mut guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *guard = std::sync::Arc::new(new_reg);
        }
        let mut preset_guard = self.inner.presets.write().await;
        let mut preset = preset_guard
            .get(&crate::types::PresetId::assistant())
            .cloned()
            .unwrap_or_else(crate::presets::Preset::default_assistant);
        preset.enabled_tools.retain(|tn| {
            !tn.as_str().starts_with(flm_agent::names::MCP_TOOL_PREFIX)
                || registered.iter().any(|r| r == tn.as_str())
        });
        for name in &registered {
            let tn = flm_agent::ToolName::new(name.clone());
            if !preset.enabled_tools.contains(&tn) {
                preset.enabled_tools.push(tn);
            }
        }
        preset_guard.register(preset);
        drop(preset_guard);
        crate::turn_prompt::bump_runtime_prompt_epoch();
        Ok(registered)
    }

    /// Reloads all configured and registered MCP server transports & tools into the live
    /// [`flm_agent::ToolRegistry`] (`P1-2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if registering MCP tools fails.
    pub async fn reload_mcp_servers(&self) -> Result<Vec<String>, ChatError> {
        match self.inner.config_service.snapshot() {
            Ok(snap) => {
                if self
                    .inner
                    .subsystems
                    .needs_mcp_config_sync(&snap.config.mcp)
                {
                    let statuses = self.sync_mcp_servers_from_config(&snap.config.mcp).await;
                    tracing::debug!(
                        servers = statuses.len(),
                        "synced MCP server config during reload_mcp_servers"
                    );
                } else {
                    let statuses = self.inner.subsystems.connect_configured_mcp_servers().await;
                    tracing::trace!(
                        servers = statuses.len(),
                        "ensured configured MCP servers connected during reload_mcp_servers"
                    );
                }
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot unavailable during reload_mcp_servers; rebinding existing transports"
                );
            }
        }
        self.rebind_mcp_tools_into_registry_and_preset().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_copy_one_based_indexing_bookmark_case_insensitivity_and_ensemble_real_tps() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = crate::ChatConfig::new(tmp.path());
        let app = ChatApp::open(cfg, std::sync::Arc::new(crate::HeadlessNoopBackend::new()))
            .await
            .expect("open ChatApp");
        let conv_id = app
            .create(crate::types::PresetId::assistant())
            .await
            .expect("create conversation");

        let mut tree = app.get_conversation(&conv_id).await.expect("get tree");
        let u1 = tree
            .append_user_message("first question".to_owned(), Vec::new())
            .expect("u1");
        assert_ne!(u1.as_str(), "");
        let a1 = tree
            .append_assistant_placeholder(Some("m1".to_owned()))
            .expect("a1");
        assert_ne!(a1.as_str(), "");
        tree.apply_event_to_active_message(&ChatEvent::Delta {
            text: "First assistant reply".to_owned(),
        })
        .expect("delta 1");
        let u2 = tree
            .append_user_message("second question".to_owned(), Vec::new())
            .expect("u2");
        assert_ne!(u2.as_str(), "");
        let a2 = tree
            .append_assistant_placeholder(Some("m1".to_owned()))
            .expect("a2");
        assert_ne!(a2.as_str(), "");
        tree.apply_event_to_active_message(&ChatEvent::Delta {
            text: "Second assistant reply".to_owned(),
        })
        .expect("delta 2");
        app.save_conversation(&conv_id, tree)
            .await
            .expect("save tree");

        let copy_0 = app
            .execute_slash_command(&conv_id, "/copy 0")
            .await
            .expect("/copy 0")
            .to_display_markdown();
        assert!(copy_0.contains("First assistant reply"), "{copy_0}");

        let copy_1 = app
            .execute_slash_command(&conv_id, "/copy 1")
            .await
            .expect("/copy 1")
            .to_display_markdown();
        assert!(copy_1.contains("First assistant reply"), "{copy_1}");

        let copy_2 = app
            .execute_slash_command(&conv_id, "/copy 2")
            .await
            .expect("/copy 2")
            .to_display_markdown();
        assert!(copy_2.contains("Second assistant reply"), "{copy_2}");

        let copy_oor = app
            .execute_slash_command(&conv_id, "/copy 9")
            .await
            .expect("/copy 9")
            .to_display_markdown();
        assert!(
            copy_oor.contains("out of range"),
            "expected out-of-range message, got: {copy_oor}"
        );

        let bm_add = app
            .execute_slash_command(&conv_id, "  /bookmark ADD MyTitle | MyBody  ")
            .await
            .expect("/bookmark ADD")
            .to_display_markdown();
        assert!(bm_add.contains("Added bookmark"), "{bm_add}");

        let bm_list = app
            .execute_slash_command(&conv_id, "/bookmark LIST")
            .await
            .expect("/bookmark LIST")
            .to_display_markdown();
        assert!(bm_list.contains("MyTitle"), "{bm_list}");

        let (ens_group, ens_outcome) = app
            .handle_ensemble_or_split_slash_command(&conv_id, "/ensemble 2 test real tps")
            .await
            .expect("ensemble")
            .expect("some ensemble");
        assert_ne!(ens_outcome.to_display_markdown(), "");
        for b in &ens_group.branches {
            assert!(b.tok_per_sec >= 0.0);
            assert!(
                (b.tok_per_sec - 42.0).abs() > f32::EPSILON,
                "tok_per_sec must not be hardcoded to 42.0"
            );
        }
    }
}
