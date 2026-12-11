#![forbid(unsafe_code)]
//! Extended `SlashCommand` handlers (`L83.H.1`) extracted from `slash_commands.rs`
//! to keep every source file strictly below 1,200 lines.

use flm_agent::Role;

use crate::{ChatApp, ChatError, ConversationId, slash_commands::SlashCommandOutcome};

/// Encodes `text` as an `XTerm` OSC 52 clipboard escape sequence (`\x1b]52;c;<base64>\x07`) (`L131.D.1`).
#[must_use]
pub fn encode_osc52_clipboard_sequence(text: &str) -> String {
    use base64::Engine as _;
    let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    format!("\x1b]52;c;{b64}\x07")
}

impl ChatApp {
    pub(crate) fn handle_batch_command(
        instruction: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let units = Self::decompose_batch_units(instruction, None);
        let plan = crate::batch_cmd::BatchExecutionPlan::new(instruction.to_owned(), units);
        plan.validate()?;
        Ok(SlashCommandOutcome::Message(format!(
            "### Batch Plan (`{instruction}`)\n\n{}",
            plan.render_approval_table()
        )))
    }

    pub(crate) async fn handle_cancel_command(
        &self,
        run_id: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let rid = crate::run::RunId::new(run_id);
        let run_stopped = match self.stop_run_internal(&rid).await {
            Ok(()) => true,
            Err(err) => {
                tracing::trace!(run_id, error = %err, "stop_run_internal completed or skipped");
                false
            }
        };
        self.inner
            .run_registry
            .update_status(&rid, crate::run::RunStatus::Stopped)
            .await;
        let cancelled = self
            .inner
            .execution_context
            .subagent_supervisor
            .cancel(run_id);
        let stopped_tasks = self.execute_stop_task_command(
            &self.inner.runtime_persistence.ownership_tree,
            Some(run_id),
        );
        Ok(SlashCommandOutcome::Message(format!(
            "Cancelled run `{run_id}` (run_stopped={run_stopped}, supervisor_cancelled={cancelled}, stopped_tasks={}).",
            stopped_tasks.len()
        )))
    }

    pub(crate) async fn handle_copy_command(
        &self,
        conv_id: &ConversationId,
        response_index: Option<usize>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let conv = self.get_conversation(conv_id).await?;
        let active = conv.active_messages();
        let msg_text = |m: &flm_agent::Message| -> String {
            m.content
                .iter()
                .filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let asst_msgs: Vec<String> = active
            .iter()
            .filter(|m| m.role == Role::Assistant)
            .map(msg_text)
            .filter(|s| !s.trim().is_empty())
            .collect();
        let selected = match response_index {
            Some(idx) => {
                let zero_based = idx.saturating_sub(1);
                match asst_msgs.get(zero_based) {
                    Some(msg) => msg.clone(),
                    None => {
                        return Ok(SlashCommandOutcome::Message(format!(
                            "Assistant response index {idx} is out of range ({} assistant message(s) available).",
                            asst_msgs.len()
                        )));
                    }
                }
            }
            None => asst_msgs
                .last()
                .cloned()
                .or_else(|| active.last().map(msg_text))
                .unwrap_or_else(|| "No assistant response available.".to_owned()),
        };

        let clipboard_path = self.store_dir().join("clipboard_latest.txt");
        if let Some(parent) = clipboard_path.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            tracing::debug!(error = %err, "failed creating clipboard_latest.txt parent dir");
        }
        std::fs::write(&clipboard_path, &selected)?;

        let os_copied = Self::try_copy_to_os_clipboard(&selected);
        let osc52 = encode_osc52_clipboard_sequence(&selected);
        let handoff_suffix = self.export_conversation_handoff(conv_id).await.map_or_else(
            |err| {
                tracing::trace!(error = %err, "handoff URI generation skipped in /copy");
                String::new()
            },
            |uri| format!("\n\n{uri}"),
        );
        Ok(SlashCommandOutcome::Message(format!(
            "Copied response to `{}` (os_clipboard={os_copied}, osc52_len={}): {selected}{osc52}{handoff_suffix}",
            clipboard_path.display(),
            osc52.len()
        )))
    }

    pub(crate) async fn handle_export_command(
        &self,
        conv_id: &ConversationId,
        format: &str,
        filename: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let fmt = if format.eq_ignore_ascii_case(crate::types::EXPORT_FORMAT_MARKDOWN)
            || format.eq_ignore_ascii_case(crate::types::EXPORT_FORMAT_MARKDOWN_SHORT)
        {
            crate::types::ExportFormat::Markdown
        } else {
            crate::types::ExportFormat::Jsonl
        };
        let bytes = self.export(conv_id.clone(), fmt).await?;
        if let Some(file) = filename {
            let trimmed = file.trim();
            let candidate = std::path::Path::new(trimmed);
            if trimmed.is_empty()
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
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /export filename '{file}': path traversal ('..') and absolute paths are forbidden"
                    ),
                });
            }
            std::fs::write(self.workdir().join(candidate), &bytes)?;
        }
        Ok(SlashCommandOutcome::Message(format!(
            "Exported `{conv_id}` as `{format}` ({} bytes).",
            bytes.len()
        )))
    }

    pub(crate) async fn handle_fewer_permission_prompts_command(
        &self,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let cfg = self.inner.config_service.snapshot().map_or_else(
            |err| {
                tracing::warn!(error = %err, "config_service.snapshot failed in slash_commands_ext; using default FlmConfig");
                flm_config::FlmConfig::default()
            },
            |snap| snap.config,
        );
        let existing_user_toml = match self.inner.config_service.loader().user_config_location() {
            Ok(loc) if std::path::Path::new(&loc).exists() => std::fs::read_to_string(&loc)
                .map_or_else(
                    |err| {
                        tracing::debug!(error = %err, "could not read existing user toml");
                        None
                    },
                    Some,
                ),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(error = %err, "could not determine user config location");
                None
            }
        };
        let report = crate::permissions_doctor::mine_fewer_permission_prompts_from_store(
            &self.inner.runtime_persistence.redb_store,
            1,
            existing_user_toml.as_deref(),
            &cfg,
        )
        .await?;
        if !report.mined_command_patterns.is_empty() {
            match self.inner.config_service.apply(report.patch.clone()).await {
                Ok(snap) => tracing::debug!(
                    layers = snap.provenance.len(),
                    "applied mined allowlist patch"
                ),
                Err(err) => {
                    tracing::warn!(error = %err, "failed applying mined allowlist patch to config_service");
                }
            }
        }
        let patterns_preview = if report.mined_command_patterns.is_empty() {
            "none".to_owned()
        } else {
            report.mined_command_patterns.join(", ")
        };
        Ok(SlashCommandOutcome::Message(format!(
            "Mined {} safe read-only allowlist patterns ({patterns_preview}).",
            report.mined_command_patterns.len()
        )))
    }

    pub(crate) async fn handle_grant_command(
        &self,
        run_id: &str,
        extra_tokens: u32,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let rid = crate::run::RunId::new(run_id);
        let granted = self
            .inner
            .run_registry
            .grant_budget(&rid, u64::from(extra_tokens))
            .await;
        tracing::debug!(run_id, extra_tokens, granted, "granted token budget");
        Ok(SlashCommandOutcome::Message(format!(
            "Granted +{extra_tokens} tokens to run `{run_id}`."
        )))
    }

    pub(crate) fn handle_init_command(&self) -> SlashCommandOutcome {
        let workdir = self.workdir();
        let agents_md_path = workdir.join("AGENTS.md");
        if workdir.is_dir() && !agents_md_path.exists() {
            let default_content = "# AGENTS.md\n\n## Workspace Instructions\n- Follow repository coding and verification conventions.\n- Run targeted unit and integration tests before finalizing changes.\n";
            if let Err(err) = std::fs::write(&agents_md_path, default_content) {
                tracing::warn!(error = %err, path = %agents_md_path.display(), "failed writing AGENTS.md during /init");
            }
        }
        SlashCommandOutcome::Message(format!(
            "Initialized workspace memory instructions in `{}`.",
            workdir.display()
        ))
    }

    pub(crate) async fn handle_permissions_command(
        &self,
        profile: Option<&str>,
    ) -> SlashCommandOutcome {
        let (applied, maybe_exec_mode) = {
            let mut session_state = self
                .inner
                .runtime_persistence
                .session_state
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let res_pair = if let Some(parsed) =
                profile.and_then(crate::permissions_doctor::PermissionProfile::parse_token)
            {
                let res = self.execute_permissions_command(&mut session_state, parsed);
                (res, Some(res.to_session_execution_mode()))
            } else {
                let current = match session_state.session_mode_override {
                    Some(flm_config::SessionExecutionMode::Anonymous) => {
                        crate::permissions_doctor::PermissionProfile::ReadOnly
                    }
                    Some(flm_config::SessionExecutionMode::Yolo) => {
                        crate::permissions_doctor::PermissionProfile::Auto
                    }
                    _ => crate::permissions_doctor::PermissionProfile::Standard,
                };
                (current, None)
            };
            drop(session_state);
            res_pair
        };
        if let Some(exec_mode) = maybe_exec_mode {
            self.inner.policy.write().await.execution_mode = exec_mode;
            let use_classifier =
                applied == crate::permissions_doctor::PermissionProfile::AutoClassifier;
            self.inner
                .subsystems
                .auto_classifier_enabled
                .store(use_classifier, std::sync::atomic::Ordering::Release);
        }
        SlashCommandOutcome::Message(format!(
            "Active permission profile: `{}`.",
            applied.as_str()
        ))
    }

    pub(crate) fn handle_ps_command(&self) -> SlashCommandOutcome {
        let entries = {
            let rings = self
                .inner
                .runtime_persistence
                .task_log_rings
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            self.execute_ps_command(&self.inner.runtime_persistence.ownership_tree, &rings)
        };
        let ids: Vec<&str> = entries.iter().map(|e| e.task_id.as_str()).collect();
        let mut msg = format!(
            "Active background tasks ({}): [{}].",
            entries.len(),
            ids.join(", ")
        );
        for e in &entries {
            if !e.log_tail_lines.is_empty() {
                use std::fmt::Write as _;
                if let Err(err) = write!(
                    msg,
                    "\n- Task `{}` ({:?}):\n  {}",
                    e.task_id,
                    e.kind,
                    e.log_tail_lines.join("\n  ")
                ) {
                    tracing::debug!(error = %err, "formatting ps task entry failed");
                }
            }
        }
        SlashCommandOutcome::Message(msg)
    }

    pub(crate) fn handle_reload_skills_command(&self) -> SlashCommandOutcome {
        let res = self.discover_zone_0c_skills(self.inner.backend.caps().max_context_length.get());
        SlashCommandOutcome::Message(format!(
            "Reloaded {} workspace skills ({} tokens in Zone 0c).",
            res.injected_skills.len(),
            res.total_injected_tokens
        ))
    }

    pub(crate) fn handle_skill_doctor_command(&self) -> SlashCommandOutcome {
        let loader = self
            .inner
            .subsystems
            .skill_loader
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        SlashCommandOutcome::Message(loader.format_skill_doctor_summary(&loader.loaded_skills))
    }

    pub(crate) fn handle_skills_command(&self) -> SlashCommandOutcome {
        let loader = self
            .inner
            .subsystems
            .skill_loader
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        SlashCommandOutcome::Message(loader.format_skills_table(&loader.loaded_skills))
    }

    pub(crate) async fn handle_stop_command(&self, target: Option<&str>) -> SlashCommandOutcome {
        let mut all =
            self.execute_stop_task_command(&self.inner.runtime_persistence.ownership_tree, target);
        if let Some(t) = target {
            if self
                .stop_run_internal(&crate::run::RunId::new(t))
                .await
                .is_ok()
            {
                all.push(t.to_owned());
            }
            if crate::turn_control::stop_turn(&self.inner, crate::types::TurnId::new(t))
                .await
                .is_ok()
            {
                all.push(t.to_owned());
            }
        } else {
            let active_run_ids: Vec<crate::run::RunId> = self
                .inner
                .active_runs
                .lock()
                .await
                .keys()
                .cloned()
                .collect();
            for rid in active_run_ids {
                if self.stop_run_internal(&rid).await.is_ok() {
                    all.push(rid.to_string());
                }
            }
            if crate::turn_control::stop_active_turn(&self.inner)
                .await
                .is_ok()
            {
                all.push("active_turn".to_owned());
            }
        }
        SlashCommandOutcome::Message(format!(
            "Stopped {} background task(s): [{}].",
            all.len(),
            all.join(", ")
        ))
    }

    pub(crate) fn handle_security_review_command(
        &self,
        base_ref: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        if let Some(raw_base) = base_ref.map(str::trim).filter(|s| !s.is_empty())
            && raw_base.starts_with('-')
        {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "invalid /security-review base_ref '{raw_base}': leading '-' git flags are forbidden"
                ),
            });
        }
        let base = base_ref
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(crate::review::DEFAULT_SECURITY_REVIEW_BASE_REF);
        let dir = self.workdir();
        let diff_str = if dir.exists() {
            match std::process::Command::new("git")
                .args(["diff", base])
                .current_dir(&dir)
                .output()
            {
                Ok(out) => String::from_utf8_lossy(&out.stdout).into_owned(),
                Err(err) => {
                    tracing::debug!(error = %err, "git diff command failed during slash command execution");
                    String::new()
                }
            }
        } else {
            String::new()
        };
        let report = crate::review::run_security_review(Some(base), &diff_str, None);
        let crit_count = report
            .findings
            .iter()
            .filter(|f| format!("{:?}", f.severity).eq_ignore_ascii_case("critical"))
            .count();
        Ok(SlashCommandOutcome::Review {
            feedback: format!(
                "Security review against `{}` completed: {} finding(s) ({} critical).",
                report.base_ref,
                report.findings.len(),
                crit_count
            ),
        })
    }

    pub(crate) async fn handle_simplify_command(
        &self,
        conv_id: &ConversationId,
        target: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        if let Some(raw_target) = target.map(str::trim).filter(|s| !s.is_empty()) {
            let candidate = std::path::Path::new(raw_target);
            if candidate.is_absolute()
                || candidate.components().any(|c| {
                    matches!(
                        c,
                        std::path::Component::ParentDir
                            | std::path::Component::RootDir
                            | std::path::Component::Prefix(_)
                    )
                })
            {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "invalid /simplify target '{raw_target}': path traversal ('..') and absolute paths are forbidden"
                    ),
                });
            }
        }
        let scope = target.unwrap_or("workspace");
        let tree = self.get_conversation(conv_id).await?;
        let active_msgs = tree.active_messages();
        let mut prompt_tokens: Vec<u32> = active_msgs
            .iter()
            .filter_map(|m| m.meta.token_count.map(|tc| tc.0))
            .collect();
        if prompt_tokens.is_empty() {
            prompt_tokens = (1..=32).collect();
        }
        let total_tokens = prompt_tokens.len().max(1);
        let snapshot = flm_agent::subagent_fork::HybridKvRecurrentSnapshot::from_parent_trajectory(
            format!("snap_simplify_{}", conv_id.as_str()),
            conv_id.as_str(),
            &prompt_tokens,
            &prompt_tokens,
            0,
            0,
            total_tokens,
        );
        let (mut workspace_files, diff_source) =
            self.collect_simplify_workspace_files(target, &active_msgs);
        let per_role_hunks = crate::simplify::analyze_workspace_simplify_hunks(
            &workspace_files,
            scope,
            &diff_source,
        );
        let report = self
            .execute_simplify_command(
                &self.inner.execution_context.subagent_supervisor,
                &snapshot,
                scope,
                &diff_source,
                &per_role_hunks,
                &mut workspace_files,
            )
            .map_err(|details| ChatError::Internal { details })?;
        let findings: Vec<String> = report
            .merged_hunks
            .iter()
            .map(|h| {
                format!(
                    "- **{}** (`{}:{}`): {}",
                    h.auditor.as_str(),
                    h.file,
                    h.start_line,
                    h.rationale
                )
            })
            .collect();
        let findings_block = if findings.is_empty() {
            String::new()
        } else {
            format!("\n{}", findings.join("\n"))
        };
        Ok(SlashCommandOutcome::Message(format!(
            "Simplified `{}` across {} read-only subagent passes (snapshot `{}`, merged_hunks={}, files=[{}]).{findings_block}",
            report.target_scope,
            report.subagent_receipts.len(),
            report.parent_snapshot_id,
            report.merged_hunks.len(),
            report.modified_files.join(", "),
        )))
    }

    pub(crate) async fn handle_verify_command(
        &self,
        recipe_arg: Option<&str>,
        save_skill: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mut recipe =
            crate::verify_cmd::VerifyRecipe::parse_cli_args(recipe_arg.unwrap_or("app"));
        recipe.save_skill = save_skill;
        let receipt = self
            .execute_verify_command(
                &self.workdir(),
                &self.inner.runtime_persistence.ownership_tree,
                &recipe,
            )
            .await?;
        if save_skill && receipt.probe_passed {
            let disc =
                self.discover_zone_0c_skills(self.inner.backend.caps().max_context_length.get());
            tracing::debug!(
                skills = disc.injected_skills.len(),
                "rediscovered zone 0c skills after verify"
            );
        }
        Ok(SlashCommandOutcome::Message(format!(
            "Verified recipe `{}` (task=`{}`, probe_passed={}, save_skill={}).",
            receipt.target_name, receipt.launched_task_id, receipt.probe_passed, save_skill
        )))
    }

    pub(crate) fn handle_schedule_command(
        &self,
        conv_id: &ConversationId,
        cron: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let now_ms = crate::scripts::now_unix_ms();
        let interval_ms = parse_schedule_interval_ms(cron);
        let timer_id = format!("tmr_slash_{}", uuid::Uuid::new_v4());
        let timer = flm_agent::durable::DurableTimerRecord {
            timer_id: timer_id.clone(),
            owner_run_id: conv_id.as_str().to_owned(),
            fire_at_unix_ms: now_ms.saturating_add(interval_ms),
            repeat_interval_ms: Some(interval_ms),
            prompt: cron.to_owned(),
            cancel_condition: flm_agent::durable::TimerCancelCondition::Never,
            notify_user_os: false,
            state: flm_agent::durable::DurableTimerState::Armed,
        };
        self.inner
            .runtime_persistence
            .durable_orchestrator
            .lock()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .schedule_timer(timer);
        self.commit_durable_ledger()?;
        Ok(SlashCommandOutcome::Message(format!(
            "Scheduled task `{timer_id}` (`{cron}`, interval_ms={interval_ms})."
        )))
    }

    pub(crate) async fn handle_approve_live_command(
        &self,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let first_pending = self
            .inner
            .pending_approvals
            .lock()
            .await
            .keys()
            .next()
            .cloned();
        if let Some(req) = first_pending {
            match crate::turn_control::respond_to_approval(
                &self.inner,
                req.clone(),
                crate::types::ApprovalDecision::AllowOnce,
            )
            .await
            {
                Ok(()) => {
                    return Ok(SlashCommandOutcome::Message(format!(
                        "Approved pending interactive tool call `{req}`."
                    )));
                }
                Err(err) => {
                    tracing::debug!(error = %err, req = %req, "failed responding to approval");
                }
            }
        }

        let mut last_denied = self
            .inner
            .runtime_persistence
            .last_denied_tool_call
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .take();
        if last_denied.is_none() {
            match self
                .inner
                .runtime_persistence
                .redb_store
                .load_pending_approvals()
                .await
            {
                Ok(pending) => {
                    if let Some(first) = pending.first() {
                        last_denied = Some(crate::permissions_doctor::LastDeniedToolCall {
                            call_id: first.tool_call_id.clone(),
                            tool_name: first.tool_name.clone(),
                            arguments: first.arguments.clone(),
                            permission: first.permission,
                            denied_reason: "pending approval".to_owned(),
                        });
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed loading pending approvals from redb store");
                }
            }
        }
        match self.execute_approve_retry_command(&mut last_denied).await {
            Ok((val, grant)) => Ok(SlashCommandOutcome::Message(format!(
                "Approved and retried `{}` (`{}`): {val}",
                grant.tool_name, grant.grant_id
            ))),
            Err(err) => {
                tracing::debug!(?err, "no pending denied tool call to retry");
                Ok(SlashCommandOutcome::Message(
                    "No pending denied tool call to retry (`UserOverride` ready).".to_owned(),
                ))
            }
        }
    }
}

fn parse_positive_u64(raw: &str) -> Option<u64> {
    raw.parse::<u64>().map_or_else(
        |err| {
            tracing::trace!(raw, error = %err, "schedule token is not a positive u64");
            None
        },
        |val| (val > 0).then_some(val),
    )
}

/// Parses a `/schedule` specification (`"every 5m"`, `"30s"`, `"*/5 * * * *"`, `"2h"`, `"500ms"`)
/// into a repeat interval in milliseconds (`L126.B.1`).
#[must_use]
pub(crate) fn parse_schedule_interval_ms(spec: &str) -> u64 {
    const UNIT_SUFFIXES: &[(&[&str], u64)] = &[
        (&["ms"], 1),
        (&["seconds", "second", "secs", "sec", "s"], 1_000),
        (&["minutes", "minute", "mins", "min", "m"], 60_000),
        (&["hours", "hour", "hrs", "hr", "h"], 3_600_000),
    ];
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if let Some(first) = tokens.first()
        && let Some(step_str) = first.strip_prefix("*/")
        && let Some(mins) = parse_positive_u64(step_str)
    {
        return mins.saturating_mul(60_000);
    }

    for (idx, tok) in tokens.iter().enumerate() {
        let lower = tok.to_ascii_lowercase();
        for (suffixes, mult) in UNIT_SUFFIXES {
            if let Some(num_str) = suffixes.iter().find_map(|sfx| lower.strip_suffix(sfx))
                && let Some(val) = parse_positive_u64(num_str)
            {
                return val.saturating_mul(*mult);
            }
        }
        if let Some(val) = parse_positive_u64(&lower) {
            if let Some(next_tok) = tokens.get(idx + 1) {
                let unit = next_tok.to_ascii_lowercase();
                for (prefix, mult) in [("ms", 1u64), ("s", 1_000), ("m", 60_000), ("h", 3_600_000)]
                {
                    if unit.starts_with(prefix) {
                        return val.saturating_mul(mult);
                    }
                }
            }
            return val.saturating_mul(1_000);
        }
    }

    60_000
}
