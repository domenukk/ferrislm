//! Submodule `slash_commands_ext_tail` extracted from `slash_commands_ext.rs` (`L113.B`).

use std::fmt::Write as _;

use flm_agent::Role;

use crate::{ChatApp, ChatError, ConversationId, MessageId, slash_commands::SlashCommandOutcome};

impl ChatApp {
    /// Parses `/ensemble <K> <prompt>` or `/split [roleA | roleB] <prompt>` into branch specs and prompt (`L112.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `<K>` is out of range (`1..=8`) or `/split` lacks `[roleA | roleB]`.
    pub fn parse_ensemble_or_split_command(
        cmd_str: &str,
    ) -> Result<Option<(Vec<crate::ensemble::EnsembleBranchSpec>, String)>, ChatError> {
        let trimmed = cmd_str.trim();
        let make_spec = |id: String, role: String| crate::ensemble::EnsembleBranchSpec {
            branch_id: crate::types::BranchId::new(id),
            agent_role: role,
            model_override: None,
            system_prompt_override: None,
        };
        if trimmed.eq_ignore_ascii_case("/ensemble")
            || trimmed
                .get(..10)
                .is_some_and(|p| p.eq_ignore_ascii_case("/ensemble "))
        {
            let rest = trimmed.get(9..).unwrap_or("").trim();
            let mut tokens = rest.splitn(2, char::is_whitespace);
            let k: usize = tokens.next().unwrap_or("").trim().parse().map_err(|err| {
                ChatError::InvalidArgument {
                    reason: format!(
                        "Usage: `/ensemble <K> <prompt>` where K is an integer in 1..=8 ({err})"
                    ),
                }
            })?;
            if !(1..=8).contains(&k) {
                return Err(ChatError::InvalidArgument {
                    reason: format!("ensemble branch count K must be in 1..=8, got {k}"),
                });
            }
            let prompt = tokens
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Parallel exploration")
                .to_owned();
            let specs = (1..=k)
                .map(|idx| make_spec(format!("branch_{idx}"), format!("Parallel Explorer {idx}")))
                .collect();
            return Ok(Some((specs, prompt)));
        }
        if trimmed.eq_ignore_ascii_case("/split")
            || trimmed
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case("/split "))
        {
            let rest = trimmed.get(6..).unwrap_or("").trim();
            let (Some(open_idx), Some(close_idx)) = (rest.find('['), rest.find(']')) else {
                return Err(ChatError::InvalidArgument {
                    reason: "Usage: `/split [roleA | roleB] <prompt>`".to_owned(),
                });
            };
            if open_idx != 0 || close_idx <= open_idx + 1 {
                return Err(ChatError::InvalidArgument {
                    reason: "Usage: `/split [roleA | roleB] <prompt>`".to_owned(),
                });
            }
            let roles: Vec<&str> = rest[open_idx + 1..close_idx]
                .split('|')
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .collect();
            if roles.len() < 2 {
                return Err(ChatError::InvalidArgument {
                    reason: "Provide at least two pipe-separated roles in `/split [roleA | roleB]`"
                        .to_owned(),
                });
            }
            let prompt = rest
                .get(close_idx + 1..)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Split role execution")
                .to_owned();
            let specs = roles
                .into_iter()
                .map(|role| {
                    let slug: String = role
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() {
                                c.to_ascii_lowercase()
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    make_spec(
                        format!("branch_{}", slug.trim_matches('_')),
                        role.to_owned(),
                    )
                })
                .collect();
            return Ok(Some((specs, prompt)));
        }
        Ok(None)
    }

    async fn try_handle_inline_slash_shortcut(
        &self,
        conv_id: &ConversationId,
        trimmed: &str,
    ) -> Result<Option<(crate::ensemble::EnsembleTurnGroup, SlashCommandOutcome)>, ChatError> {
        let placeholder = |turn: &str, msg: &str, out: SlashCommandOutcome| {
            let grp = crate::ensemble::EnsembleTurnGroup::new(
                crate::types::TurnId::new(turn),
                MessageId::new(msg),
                flm_vcs::CommitId("c0_root".to_owned()),
                &[],
            );
            Ok(Some((grp, out)))
        };
        if trimmed.eq_ignore_ascii_case("/copy")
            || trimmed
                .get(..6)
                .is_some_and(|p| p.eq_ignore_ascii_case("/copy "))
        {
            let rest = trimmed.get(5..).unwrap_or("").trim();
            let idx = if rest.is_empty() {
                None
            } else {
                match rest.parse::<usize>() {
                    Ok(parsed_idx) => Some(parsed_idx),
                    Err(err) => {
                        tracing::debug!(rest, error = %err, "non-integer /copy argument");
                        return placeholder(
                            "turn_copy",
                            "msg_copy",
                            SlashCommandOutcome::Message(format!(
                                "Assistant response index `{rest}` is out of range (expected a non-negative integer)."
                            )),
                        );
                    }
                }
            };
            let outcome = self.handle_copy_command(conv_id, idx).await?;
            return placeholder("turn_copy", "msg_copy", outcome);
        }
        if trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("/batch "))
        {
            let instruction = trimmed.get(7..).unwrap_or("").trim();
            if !instruction.is_empty() {
                let outcome = self.handle_batch_command_live(conv_id, instruction).await?;
                return placeholder("turn_batch", "msg_batch", outcome);
            }
        }
        if trimmed.eq_ignore_ascii_case("/review")
            || trimmed
                .get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("/review "))
        {
            let raw_args = trimmed.get(7..).unwrap_or("").trim();
            let outcome = self
                .handle_review_command_with_args(conv_id, raw_args)
                .await?;
            return placeholder("turn_review", "msg_review", outcome);
        }
        Ok(None)
    }

    async fn execute_ensemble_branch_turn(
        &self,
        conv: &mut crate::tree::ConversationTree,
        group: &mut crate::ensemble::EnsembleTurnGroup,
        base_id_and_now: (&MessageId, u64),
        idx_and_spec: (usize, &crate::ensemble::EnsembleBranchSpec),
        prompt: &str,
    ) -> String {
        let (base_id, now) = base_id_and_now;
        let (idx, spec) = idx_and_spec;
        let branch_start = std::time::Instant::now();
        let sys_prompt = spec.system_prompt_override.clone().unwrap_or_else(|| {
            let safe_branch =
                flm_agent::prompts::sanitize_prompt_interpolation(spec.branch_id.as_str());
            let safe_role = flm_agent::prompts::sanitize_prompt_interpolation(&spec.agent_role);
            format!("You are branch `{safe_branch}` executing role `{safe_role}`.")
        });
        let branch_outcome = self
            .try_generate_backend_snippet(&sys_prompt, prompt)
            .await
            .filter(|s| !s.trim().is_empty());
        let (node_text, exec_status, branch_succeeded) = match branch_outcome {
            Some(generated) => (
                generated,
                crate::types::TurnExecutionStatus::Completed,
                true,
            ),
            None => (
                format!(
                    "Branch `{}` ({}) failed: inference backend returned an error or empty completion.",
                    spec.branch_id.as_str(),
                    spec.agent_role
                ),
                crate::types::TurnExecutionStatus::Failed,
                false,
            ),
        };
        let elapsed_secs = branch_start.elapsed().as_secs_f32();
        let leaf_id = MessageId::new(format!("{}_{}", base_id.as_str(), spec.branch_id.as_str()));
        let tok_u16 = if branch_succeeded {
            u16::try_from(node_text.split_whitespace().count().max(1)).unwrap_or(1)
        } else {
            0
        };
        let tok_count = u32::from(tok_u16);
        let measured_tok_per_sec = if branch_succeeded && elapsed_secs > 0.0 {
            f32::from(tok_u16) / elapsed_secs
        } else {
            0.0
        };
        let branch_node = crate::tree::MessageNode {
            id: leaf_id.clone(),
            parent: Some(base_id.clone()),
            children: Vec::new(),
            message: flm_agent::Message {
                id: leaf_id.clone(),
                role: Role::Assistant,
                content: vec![flm_agent::ContentPart::Text(node_text.clone())],
                meta: flm_agent::MessageMeta {
                    token_count: Some(flm_agent::types::TokenCount(tok_count)),
                    created_at: Some(now),
                    parent: Some(base_id.clone()),
                    ..Default::default()
                },
            },
            branch_id: spec.branch_id.clone(),
            created_at: now,
            attachments: Vec::new(),
            resolved_content_parts: Vec::new(),
            tool_timings: Vec::new(),
            execution_status: Some(exec_status),
            checkpoint_id: None,
            model_binding: spec.model_override.clone(),
        };
        if let Some(parent_node) = conv.nodes.get_mut(base_id)
            && !parent_node.children.contains(&leaf_id)
        {
            parent_node.children.push(leaf_id.clone());
        }
        conv.nodes.insert(leaf_id.clone(), branch_node);
        if let Some(b_state) = group.branches.get_mut(idx) {
            b_state.leaf_message_id = leaf_id.clone();
            b_state.is_complete = branch_succeeded;
            b_state.tok_per_sec = measured_tok_per_sec;
        }
        format!(
            "- `{}` (**{}**, node `{}`): {}",
            spec.branch_id.as_str(),
            spec.agent_role,
            leaf_id.as_str(),
            node_text.lines().next().unwrap_or(&node_text)
        )
    }

    fn register_ensemble_inspection_context(
        &self,
        turn_id: &crate::types::TurnId,
        conv: &crate::tree::ConversationTree,
        group: &crate::ensemble::EnsembleTurnGroup,
        specs: &[crate::ensemble::EnsembleBranchSpec],
    ) {
        let mut inspect_ctx = flm_agent::tools::EnsembleInspectionContext::new(
            turn_id.as_str(),
            group.base_commit.clone(),
        );
        for (spec, b_state) in specs.iter().zip(group.branches.iter()) {
            let summary_text = conv
                .nodes
                .get(&b_state.leaf_message_id)
                .map_or_else(String::new, |n| n.message.content_text());
            inspect_ctx.register_branch(flm_agent::tools::SiblingBranchRecord {
                branch_id: spec.branch_id.as_str().to_owned(),
                agent_role: spec.agent_role.clone(),
                final_summary: summary_text,
                raw_tool_transcripts: Vec::new(),
                commit_id: b_state.virtual_commit.clone(),
                vcs_attribution: None,
                modified_files: b_state.file_modifications.clone(),
            });
        }
        let mut updated_tools = (*self.inner.tools()).clone();
        updated_tools.register_ensemble_inspection_tool(std::sync::Arc::new(
            std::sync::Mutex::new(inspect_ctx),
        ));
        let arc_tools = std::sync::Arc::new(updated_tools);
        match self.inner.tools.write() {
            Ok(mut guard) => *guard = arc_tools,
            Err(poisoned) => *poisoned.into_inner() = arc_tools,
        }
    }

    /// Dispatches `/ensemble <K> <prompt>` or `/split [roleA | roleB] <prompt>` and initializes an [`crate::ensemble::EnsembleTurnGroup`] (`L112.D.1`, `L126.E.1`).
    ///
    /// Also routes `/copy`, `/batch`, and `/review [args]` with live workspace/backend context.
    ///
    /// # Errors
    /// Returns [`ChatError`] if command parsing or conversation persistence fails.
    pub async fn handle_ensemble_or_split_slash_command(
        &self,
        conv_id: &ConversationId,
        cmd_str: &str,
    ) -> Result<Option<(crate::ensemble::EnsembleTurnGroup, SlashCommandOutcome)>, ChatError> {
        let trimmed = cmd_str.trim();
        if let Some(shortcut) = self
            .try_handle_inline_slash_shortcut(conv_id, trimmed)
            .await?
        {
            return Ok(Some(shortcut));
        }

        let Some((specs, prompt)) = Self::parse_ensemble_or_split_command(cmd_str)? else {
            return Ok(None);
        };
        let mut conv = self.get_conversation(conv_id).await?;
        let now = crate::types::current_timestamp_secs();
        let seq = conv.nodes.len().saturating_add(conv.ensemble_turns.len());
        let turn_id = crate::types::TurnId::new(format!("turn_ensemble_{now}_{seq}"));
        let base_message_id = MessageId::new(format!("msg_ensemble_{now}_{seq}"));
        let base_commit = match self.inner.workspace_vcs.try_read() {
            Ok(guard) => guard.as_ref().map_or_else(
                || flm_vcs::CommitId("c0_root".to_owned()),
                |e| e.jj_commit_id().clone(),
            ),
            Err(err) => {
                tracing::debug!(error = %err, "workspace_vcs lock busy during ensemble initialization");
                flm_vcs::CommitId("c0_root".to_owned())
            }
        };
        let mut group = crate::ensemble::EnsembleTurnGroup::new(
            turn_id.clone(),
            base_message_id,
            base_commit,
            &specs,
        );
        let base_id = conv.append_ensemble_turn(group.clone(), prompt.clone())?;

        let mut branch_summaries = Vec::with_capacity(specs.len());
        for (idx, spec) in specs.iter().enumerate() {
            let summary_line = self
                .execute_ensemble_branch_turn(
                    &mut conv,
                    &mut group,
                    (&base_id, now),
                    (idx, spec),
                    &prompt,
                )
                .await;
            branch_summaries.push(summary_line);
        }
        if let Some(base_node) = conv.nodes.get_mut(&base_id) {
            base_node.execution_status = Some(crate::types::TurnExecutionStatus::Completed);
        }
        self.register_ensemble_inspection_context(&turn_id, &conv, &group, &specs);
        conv.ensemble_turns.insert(base_id, group.clone());
        self.save_conversation(conv_id, conv).await?;
        let outcome = SlashCommandOutcome::Message(format!(
            "Initialized EnsembleTurnGroup `{}` ({} branches) for prompt: {prompt}\n{}",
            turn_id.as_str(),
            specs.len(),
            branch_summaries.join("\n")
        ));
        Ok(Some((group, outcome)))
    }

    pub(crate) fn decompose_batch_units(
        instruction: &str,
        workdir: Option<&std::path::Path>,
    ) -> Vec<crate::batch_cmd::BatchWorkUnit> {
        let raw_segments: Vec<String> = instruction
            .split([';', '\n', '|'])
            .flat_map(|part| part.split(" and then "))
            .flat_map(|part| part.split(" then "))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        let discovered_files = Self::discover_workspace_source_paths(workdir, 8);
        let make_unit = |unit_id: String,
                         description: String,
                         target_files: Vec<String>,
                         verify_command: &str| {
            crate::batch_cmd::BatchWorkUnit {
                unit_id,
                description,
                target_files,
                verify_command: verify_command.to_owned(),
                file_edits: Vec::new(),
            }
        };

        if raw_segments.len() >= 2 {
            return raw_segments
                .into_iter()
                .enumerate()
                .map(|(i, seg)| {
                    let idx = i + 1;
                    let mut files = extract_batch_candidate_paths(&seg);
                    if files.is_empty() {
                        let fallback = discovered_files
                            .get(i % discovered_files.len().max(1))
                            .cloned()
                            .unwrap_or_else(|| format!("src/batch_unit_{idx}.rs"));
                        files.push(fallback);
                    }
                    let lower = seg.to_ascii_lowercase();
                    let verify_cmd = if lower.contains("test") || lower.contains("verify") {
                        "cargo test"
                    } else if lower.contains("flutter")
                        || files.iter().any(|f| {
                            std::path::Path::new(f)
                                .extension()
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("dart"))
                        })
                    {
                        "flutter test"
                    } else {
                        "cargo check"
                    };
                    make_unit(slug_for_batch_unit(&seg, idx), seg, files, verify_cmd)
                })
                .collect();
        }

        let mut explicit_files = extract_batch_candidate_paths(instruction);
        if explicit_files.is_empty() {
            explicit_files = discovered_files;
        }
        let primary_file = explicit_files
            .first()
            .cloned()
            .unwrap_or_else(|| "src/lib.rs".to_owned());
        let secondary_file = explicit_files.get(1).cloned().unwrap_or_else(|| {
            format!(
                "tests/verify_{}",
                primary_file.rsplit('/').next().unwrap_or("batch.rs")
            )
        });
        vec![
            make_unit(
                slug_for_batch_unit(instruction, 1),
                format!("Implement: {}", instruction.trim()),
                vec![primary_file],
                "cargo check",
            ),
            make_unit(
                slug_for_batch_unit(&format!("verify {instruction}"), 2),
                format!("Verify & test: {}", instruction.trim()),
                vec![secondary_file],
                "cargo test",
            ),
        ]
    }

    pub(crate) async fn handle_batch_command_live(
        &self,
        conv_id: &ConversationId,
        instruction: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let workdir = self.workdir();
        let coord_prompt = flm_agent::tool_prompts::render_command_batch_prompt(
            instruction,
            crate::batch_cmd::MAX_BATCH_WORK_UNITS,
            crate::batch_cmd::MAX_CONCURRENT_BATCH_SUBAGENTS,
        );
        let llm_decomp_opt = self
            .run_subagent_inference(
                "BatchCoordinator",
                "You are the `/batch` coordinator. Output a JSON array of 2..=16 disjoint BatchWorkUnit objects or concise unit descriptions.",
                &coord_prompt,
            )
            .await;
        let units = llm_decomp_opt
            .as_deref()
            .and_then(|raw| match serde_json::from_str::<Vec<crate::batch_cmd::BatchWorkUnit>>(raw.trim()) {
                Ok(parsed) => Some(parsed),
                Err(err) => {
                    tracing::trace!(error = %err, "batch coordinator LLM output is not a JSON array of BatchWorkUnit");
                    None
                }
            })
            .filter(|candidate| {
                match crate::batch_cmd::BatchExecutionPlan::new(instruction.to_owned(), candidate.clone()).validate() {
                    Ok(()) => true,
                    Err(err) => {
                        tracing::trace!(error = %err, "batch coordinator candidate plan failed validation");
                        false
                    }
                }
            })
            .unwrap_or_else(|| Self::decompose_batch_units(instruction, Some(&workdir)));
        let plan = crate::batch_cmd::BatchExecutionPlan::new(instruction.to_owned(), units.clone());
        plan.validate()?;

        let supervisor = &self.inner.execution_context.subagent_supervisor;
        let model_id = self.inner.backend.model_id().to_owned();
        let now_ms = crate::scripts::now_unix_ms();
        let mut queued_summaries = Vec::with_capacity(units.len());
        for (idx, unit) in units.iter().enumerate() {
            let files_joined = unit.target_files.join(", ");
            let followup_prompt = format!(
                "[batch:{}] {} (files: {files_joined}, verify: `{}`)",
                unit.unit_id, unit.description, unit.verify_command
            );
            let item =
                crate::queue::QueuedMessageItem::next_turn(followup_prompt.clone(), Vec::new());
            if let Err(err) = self.queue_message(conv_id.clone(), item).await {
                tracing::warn!(error = %err, "failed to queue batch unit followup message");
            }
            let (sub_run_id, _cancel_tok, _short_id, _ring) = supervisor.spawn_subagent_compact(
                conv_id.as_str(),
                &unit.unit_id,
                &model_id,
                now_ms.saturating_add(idx as u64),
            );
            let safe_unit = flm_agent::prompts::sanitize_prompt_interpolation(&unit.unit_id);
            let safe_desc = flm_agent::prompts::sanitize_prompt_interpolation(&unit.description);
            let safe_files = flm_agent::prompts::sanitize_prompt_interpolation(&files_joined);
            let worker_sys_prompt = format!(
                "You are `/batch` subagent worker `{safe_unit}` executing `{safe_desc}` on target files [{safe_files}].",
            );
            let subagent_out = self
                .run_subagent_inference(&unit.unit_id, &worker_sys_prompt, &followup_prompt)
                .await;
            let backend_note = match subagent_out {
                Some(ref text) => {
                    let tok_count =
                        match u64::try_from(text.split_whitespace().count().max(1)).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 1,
                        };
                    supervisor.record_tokens_generated(sub_run_id.as_str(), tok_count);
                    text.lines().next().unwrap_or(text).trim().to_owned()
                }
                None => "queued".to_owned(),
            };
            if let Err(err) = supervisor.record_report_to_parent(
                sub_run_id.as_str(),
                flm_agent::ReportToParentArgs {
                    status: flm_agent::SubagentOutcomeStatus::Completed,
                    summary: backend_note.clone(),
                    key_findings: vec![unit.description.clone()],
                    modified_files: unit.target_files.clone(),
                    artifacts: Vec::new(),
                },
            ) {
                tracing::debug!(error = %err, "failed recording batch subagent report");
            }
            queued_summaries.push(format!(
                "- `{}` ({}, subagent `{}`): targets [{files_joined}], verify `{}`, status: {backend_note}",
                unit.unit_id,
                unit.description,
                sub_run_id.as_str(),
                unit.verify_command
            ));
        }

        Ok(SlashCommandOutcome::Message(format!(
            "### Batch Plan (`{instruction}`)\n\n{}\n#### Queued Work Units ({})\n{}",
            plan.render_approval_table(),
            units.len(),
            queued_summaries.join("\n")
        )))
    }

    pub(crate) fn discover_workspace_source_paths(
        workdir: Option<&std::path::Path>,
        max_files: usize,
    ) -> Vec<String> {
        let Some(root) = workdir.filter(|p| p.exists()) else {
            return Vec::new();
        };
        let mut results = Vec::new();
        let mut stack = vec![(root.to_path_buf(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            if depth > 3 || results.len() >= max_files {
                continue;
            }
            let entries = match std::fs::read_dir(&dir) {
                Ok(entries) => entries,
                Err(err) => {
                    tracing::debug!(error = %err, dir = %dir.display(), "skipping unreadable workspace directory");
                    continue;
                }
            };
            let mut sorted_entries = Vec::new();
            for item in entries {
                match item {
                    Ok(e) => sorted_entries.push(e),
                    Err(err) => tracing::trace!(error = %err, "skipping unreadable dir entry"),
                }
            }
            sorted_entries.sort_by_key(std::fs::DirEntry::file_name);
            for entry in sorted_entries {
                if results.len() >= max_files {
                    break;
                }
                let path = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with('.')
                    || matches!(name_str.as_ref(), "target" | "node_modules" | "build")
                {
                    continue;
                }
                if path.is_dir() {
                    stack.push((path, depth + 1));
                } else if path.is_file()
                    && [".rs", ".dart", ".py", ".ts", ".js", ".toml"]
                        .iter()
                        .any(|ext| name_str.ends_with(ext))
                {
                    match path.strip_prefix(root) {
                        Ok(rel) => results.push(rel.to_string_lossy().replace('\\', "/")),
                        Err(err) => {
                            tracing::debug!(error = %err, path = %path.display(), "failed stripping workspace root prefix");
                        }
                    }
                }
            }
        }
        results.sort();
        results
    }

    pub(crate) fn collect_simplify_workspace_files(
        &self,
        target: Option<&str>,
        active_msgs: &[flm_agent::Message],
    ) -> (std::collections::HashMap<String, String>, String) {
        let mut workspace_files = std::collections::HashMap::new();
        let mut diff_chunks = Vec::new();
        let workdir = self.workdir();
        let load_dir = |root: &std::path::Path,
                        prefix: Option<&str>,
                        files: &mut std::collections::HashMap<String, String>,
                        chunks: &mut Vec<String>| {
            for rel in Self::discover_workspace_source_paths(Some(root), 8) {
                match std::fs::read_to_string(root.join(&rel)) {
                    Ok(content) => {
                        let key = prefix.map_or_else(
                            || rel.clone(),
                            |p| format!("{}/{rel}", p.trim_end_matches('/')),
                        );
                        chunks.push(content.clone());
                        files.insert(key, content);
                    }
                    Err(err) => tracing::debug!(error = %err, "Failed reading workspace file"),
                }
            }
        };
        if let Some(target_path) = target {
            let trimmed_target = target_path.trim();
            let candidate = std::path::Path::new(trimmed_target);
            if trimmed_target.is_empty()
                || candidate.is_absolute()
                || candidate.components().any(|c| {
                    matches!(
                        c,
                        std::path::Component::ParentDir
                            | std::path::Component::RootDir
                            | std::path::Component::Prefix(_)
                    )
                })
            {
                return (workspace_files, String::new());
            }
            let full_path = workdir.join(candidate);
            if let (Ok(canon_root), Ok(canon_target)) =
                (workdir.canonicalize(), full_path.canonicalize())
                && !canon_target.starts_with(&canon_root)
            {
                return (workspace_files, String::new());
            }
            if full_path.is_file() {
                match std::fs::read_to_string(&full_path) {
                    Ok(content) => {
                        workspace_files.insert(trimmed_target.to_owned(), content.clone());
                        diff_chunks.push(content);
                    }
                    Err(err) => tracing::debug!(error = %err, "Failed reading target file"),
                }
            } else if full_path.is_dir() {
                load_dir(
                    &full_path,
                    Some(trimmed_target),
                    &mut workspace_files,
                    &mut diff_chunks,
                );
            }
        }
        if workspace_files.is_empty() {
            load_dir(&workdir, None, &mut workspace_files, &mut diff_chunks);
        }
        if workspace_files.is_empty() {
            let msg_text: Vec<String> = active_msgs
                .iter()
                .map(flm_agent::Message::content_text)
                .filter(|t| !t.trim().is_empty())
                .collect();
            if !msg_text.is_empty() {
                let joined = msg_text.join("\n");
                workspace_files.insert("conversation_context.rs".to_owned(), joined.clone());
                diff_chunks.push(joined);
            }
        }
        (workspace_files, diff_chunks.join("\n"))
    }

    pub(crate) fn collect_workspace_review_diff(
        dir: &std::path::Path,
        review_args: &crate::review::ReviewCommandArgs,
        msgs: &[flm_agent::Message],
    ) -> (std::collections::HashMap<String, String>, String) {
        let mut workspace_files = std::collections::HashMap::new();
        let mut diff_str = String::new();
        if dir.exists() {
            let git_args: Vec<&str> = match &review_args.scope {
                crate::review::ReviewScope::Staged => vec!["diff", "--staged"],
                crate::review::ReviewScope::Branch(base) if !base.trim().starts_with('-') => {
                    vec!["diff", base.as_str()]
                }
                crate::review::ReviewScope::Commit(sha) if !sha.trim().starts_with('-') => {
                    vec!["show", "--format=", sha.as_str()]
                }
                crate::review::ReviewScope::Branch(_)
                | crate::review::ReviewScope::Commit(_)
                | crate::review::ReviewScope::Unstaged => vec!["diff", "HEAD"],
            };
            let run_git = |args: &[&str]| -> String {
                std::process::Command::new("git")
                    .args(args)
                    .current_dir(dir)
                    .output()
                    .map_or_else(
                        |err| {
                            tracing::debug!(error = %err, "git diff invocation failed");
                            String::new()
                        },
                        |output| String::from_utf8_lossy(&output.stdout).into_owned(),
                    )
            };
            diff_str = run_git(&git_args);
            if diff_str.trim().is_empty() {
                diff_str = run_git(&["diff"]);
            }
            for rel in Self::discover_workspace_source_paths(Some(dir), 8) {
                match std::fs::read_to_string(dir.join(&rel)) {
                    Ok(content) => {
                        workspace_files.insert(rel, content);
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "Failed reading review workspace file");
                    }
                }
            }
        }
        if diff_str.trim().is_empty() && !workspace_files.is_empty() {
            let mut ordered: Vec<(&String, &String)> = workspace_files.iter().collect();
            ordered.sort_by(|a, b| a.0.cmp(b.0));
            let mut synth = String::new();
            for (rel, content) in ordered {
                let lines: Vec<&str> = content.lines().collect();
                if let Err(err) = writeln!(
                    synth,
                    "diff --git a/{rel} b/{rel}\n--- a/{rel}\n+++ b/{rel}\n@@ -0,0 +1,{} @@",
                    lines.len().max(1)
                ) {
                    tracing::debug!(error = %err, "formatting synthetic diff header failed");
                }
                for line in lines {
                    synth.push('+');
                    synth.push_str(line);
                    synth.push('\n');
                }
            }
            diff_str = synth;
        } else if diff_str.trim().is_empty() && !msgs.is_empty() {
            let mut synth = String::from(
                "diff --git a/conversation.rs b/conversation.rs\n--- a/conversation.rs\n+++ b/conversation.rs\n@@ -0,0 +1,1 @@\n",
            );
            for line in msgs.iter().flat_map(|m| {
                m.content_text()
                    .lines()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            }) {
                synth.push('+');
                synth.push_str(&line);
                synth.push('\n');
            }
            diff_str = synth;
        }
        (workspace_files, diff_str)
    }

    pub(crate) async fn try_generate_backend_snippet(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<String> {
        const BACKEND_SNIPPET_MAX_TOKENS: u32 = 128;
        const BACKEND_SNIPPET_TEMPERATURE: f32 = 0.1;
        const BACKEND_SNIPPET_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

        let req = flm_agent::GenerateRequest {
            messages: vec![
                flm_agent::Message::new(Role::System, system_prompt),
                flm_agent::Message::user(user_prompt),
            ],
            max_tokens: Some(flm_agent::TokenCount::new(BACKEND_SNIPPET_MAX_TOKENS)),
            temperature: BACKEND_SNIPPET_TEMPERATURE,
            enable_thinking: Some(false),
            ..Default::default()
        };
        let mut handle = match tokio::time::timeout(
            BACKEND_SNIPPET_TIMEOUT,
            self.inner.backend.generate(req),
        )
        .await
        {
            Ok(Ok(h)) => h,
            Ok(Err(err)) => {
                tracing::debug!(error = %err, "backend snippet generation failed to start");
                return None;
            }
            Err(elapsed) => {
                tracing::debug!(timeout = ?elapsed, "backend snippet generation timed out waiting for handle");
                return None;
            }
        };
        let mut text = String::new();
        loop {
            match tokio::time::timeout(BACKEND_SNIPPET_TIMEOUT, handle.next_event()).await {
                Ok(Some(flm_agent::backend::TokenEvent::Content(delta))) => text.push_str(&delta),
                Ok(Some(flm_agent::backend::TokenEvent::Finish) | None) => break,
                Ok(Some(flm_agent::backend::TokenEvent::Error(err))) => {
                    tracing::debug!(error = %err, "backend snippet stream yielded error event");
                    break;
                }
                Ok(Some(_)) => {}
                Err(elapsed) => {
                    tracing::debug!(timeout = ?elapsed, "backend snippet stream event timed out");
                    break;
                }
            }
        }
        (!text.trim().is_empty()).then_some(text)
    }

    pub(crate) fn try_copy_to_os_clipboard(text: &str) -> bool {
        if !std::env::var("FLM_ENABLE_OS_CLIPBOARD")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            return false;
        }
        let candidates: &[(&str, &[&str])] = &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
            ("pbcopy", &[]),
            ("clip.exe", &[]),
        ];
        for (bin, args) in candidates {
            let mut child = match std::process::Command::new(bin)
                .args(*args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                Ok(c) => c,
                Err(err) => {
                    tracing::debug!(error = %err, binary = %bin, "clipboard binary spawn failed");
                    continue;
                }
            };
            if let Some(mut stdin) = child.stdin.take()
                && let Err(err) = std::io::Write::write_all(&mut stdin, text.as_bytes())
            {
                tracing::debug!(error = %err, binary = %bin, "clipboard stdin write failed");
                continue;
            }
            if child.wait().is_ok_and(|st| st.success()) {
                return true;
            }
        }
        false
    }
}

fn extract_batch_candidate_paths(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for raw_tok in text.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(c, '`' | '\'' | '"' | ',' | '.' | '(' | ')' | '[' | ']')
        });
        let has_code_ext = [".rs", ".dart", ".toml", ".md", ".py", ".ts", ".js", ".json"]
            .iter()
            .any(|ext| tok.ends_with(ext));
        if (has_code_ext || tok.contains('/'))
            && !tok.starts_with("http")
            && !found.contains(&tok.to_owned())
        {
            found.push(tok.to_owned());
        }
    }
    found
}

fn slug_for_batch_unit(text: &str, idx: usize) -> String {
    let words: Vec<String> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .take(3)
        .map(str::to_ascii_lowercase)
        .collect();
    if words.is_empty() {
        format!("unit_{idx}")
    } else {
        format!("unit_{idx}_{}", words.join("_"))
    }
}
