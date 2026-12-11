#![forbid(unsafe_code)]
//! Claude Code power-user parity slash commands on [`ChatApp`]:
//! `/create-skill`, `/effort`, `/insights`, `/loop`, `/plugin`, `/recap`,
//! `/remote-control`, and `/retro` (`/learn`).

use std::path::{Path, PathBuf};

use flm_config::{
    PluginRegistryStore, PluginValidationSeverity, ReasoningEffortLevel,
    security::{canonicalize_clean, resolve_sandboxed_path},
    validate_plugin_dir,
};

use crate::{
    app::ChatApp,
    commands::insights_recap::{SessionInsightsReport, SessionRecap, parse_loop_interval},
    error::ChatError,
    slash_outcome::SlashCommandOutcome,
    types::{ConversationId, Page, ThinkingMode, current_timestamp_secs},
    universal_mesh::{
        RemoteControlDelegate as _, RemoteControlHandle, build_remote_control_router,
    },
};

const SKILLS_REL_ROOT: &str = ".flm/skills";
const SKILL_MANIFEST_FILE: &str = "SKILL.md";
const INSIGHTS_HTML_REL_PATH: &str = ".flm/insights.html";
const DEFAULT_HOST_LABEL: &str = "ferrislm-session";
const LOOP_TICKER_POLL_SECS: u64 = 5;
const GIT_URL_SCHEMES: [&str; 2] = ["https://", "ssh://"];
const MAX_INSIGHTS_CONVERSATIONS: usize = 200;

fn is_valid_skill_slug(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('-')
        && !name.ends_with('-')
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn looks_like_git_plugin_source(raw: &str) -> bool {
    let trimmed = raw.trim();
    if GIT_URL_SCHEMES.iter().any(|p| trimmed.starts_with(p)) {
        return true;
    }
    trimmed.split_once(':').is_some_and(|(host, repo)| {
        !host.is_empty() && !repo.is_empty() && host.contains('@') && !host.contains('/')
    })
}

fn sanitize_yaml_scalar(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if matches!(c, '\r' | '\n' | '\0') {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .replace('"', "'")
        .trim()
        .to_owned()
}

fn render_scaffolded_skill_markdown(slug: &str, raw_description: &str) -> String {
    let safe_desc = sanitize_yaml_scalar(raw_description);
    format!(
        "---\n\
name: {slug}\n\
description: \"{safe_desc}\"\n\
context: inline\n\
allowed_tools: [file_read, grep, glob, edit_file, shell]\n\
---\n\
# {slug}\n\
\n\
## When to Use\n\
- {safe_desc}\n\
\n\
## Workflow\n\
1. Inspect the relevant target files before proposing or applying edits.\n\
2. Apply minimal, strongly-typed changes following project invariants.\n\
3. Run deterministic build, lint, and test verification before reporting done.\n"
    )
}

fn resolve_confined_write_target(workdir: &Path, rel_path: &str) -> Result<PathBuf, ChatError> {
    let canon_root = canonicalize_clean(workdir).map_err(|err| ChatError::Internal {
        details: format!(
            "cannot canonicalize workspace root '{}': {err}",
            workdir.display()
        ),
    })?;
    let target = resolve_sandboxed_path(&canon_root, rel_path).map_err(|err| {
        ChatError::InvalidArgument {
            reason: format!("unsafe write target '{rel_path}': {err}"),
        }
    })?;
    let mut cursor = canon_root.clone();
    match target.strip_prefix(&canon_root) {
        Ok(rel) => {
            for comp in rel.components() {
                cursor.push(comp);
                match std::fs::symlink_metadata(&cursor) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        return Err(ChatError::InvalidArgument {
                            reason: format!(
                                "refusing to write through symlink '{}'",
                                cursor.display()
                            ),
                        });
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
                    Err(err) => {
                        return Err(ChatError::Io {
                            details: err.to_string(),
                        });
                    }
                }
            }
        }
        Err(err) => {
            return Err(ChatError::InvalidArgument {
                reason: format!("resolved path escaped workspace root: {err}"),
            });
        }
    }
    Ok(target)
}

impl ChatApp {
    /// Handles `/create-skill <name> [description]` by scaffolding `.flm/skills/<name>/SKILL.md`
    /// safely inside the workspace sandbox and reloading the shared `SkillLoader`.
    pub(crate) fn handle_create_skill_command(
        &self,
        skill_name: &str,
        summary: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let slug = skill_name.trim().to_ascii_lowercase();
        if !is_valid_skill_slug(&slug) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "invalid skill name '{skill_name}': use lowercase letters, digits, '-' or '_' (max 64 chars)"
                ),
            });
        }
        let desc = summary
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Reusable project workflow skill");
        let workdir = self.workdir();
        let rel_file = format!("{SKILLS_REL_ROOT}/{slug}/{SKILL_MANIFEST_FILE}");
        let skill_file = resolve_confined_write_target(&workdir, &rel_file)?;
        if let Some(parent) = skill_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = render_scaffolded_skill_markdown(&slug, desc);
        std::fs::write(&skill_file, content)?;
        let reloaded =
            self.discover_zone_0c_skills(self.inner.backend.caps().max_context_length.get());
        Ok(SlashCommandOutcome::Message(format!(
            "Created skill `{slug}` at `{}` and reloaded {} skills ({} tokens in Zone 0c).",
            skill_file.display(),
            reloaded.injected_skills.len(),
            reloaded.total_injected_tokens
        )))
    }

    /// Handles `/effort [low|medium|high|max]` by querying or updating the active unified
    /// reasoning effort tier and aligning the conversation's thinking mode & token budget.
    pub(crate) async fn handle_effort_command(
        &self,
        conv_id: &ConversationId,
        level: Option<ReasoningEffortLevel>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let Some(new_level) = level else {
            let current = self
                .inner
                .subsystems
                .active_effort
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .unwrap_or(ReasoningEffortLevel::Medium);
            return Ok(SlashCommandOutcome::Message(format!(
                "Active reasoning effort: `{}` (thinking budget: {} tokens). Usage: `/effort low|medium|high|max`.",
                current.as_str(),
                current.default_thinking_budget()
            )));
        };
        {
            let mut guard = self
                .inner
                .subsystems
                .active_effort
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *guard = Some(new_level);
        }
        let target_mode = match new_level {
            ReasoningEffortLevel::Low => ThinkingMode::Compact,
            ReasoningEffortLevel::Medium => ThinkingMode::Auto,
            ReasoningEffortLevel::High | ReasoningEffortLevel::Max => ThinkingMode::On,
        };
        let mut conv = self.get_conversation(conv_id).await?;
        {
            let mut presets = self.inner.presets.write().await;
            let mut preset = presets
                .get(&conv.preset)
                .cloned()
                .unwrap_or_else(crate::presets::Preset::default_assistant);
            preset.thinking_enabled = true;
            preset.thinking_mode = target_mode;
            presets.register(preset);
        }
        conv.updated_at = current_timestamp_secs();
        self.save_tree(conv_id, conv, Vec::new()).await?;
        Ok(SlashCommandOutcome::Message(format!(
            "Reasoning effort set to `{}` (thinking mode: `{:?}`, default budget: {} tokens).",
            new_level.as_str(),
            target_mode,
            new_level.default_thinking_budget()
        )))
    }

    /// Handles `/insights [--html]` over stored conversation trajectories.
    pub(crate) async fn handle_insights_command(
        &self,
        html: bool,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let summaries = self
            .conversations(Page {
                limit: MAX_INSIGHTS_CONVERSATIONS,
                offset: 0,
            })
            .await?;
        let mut trees = Vec::with_capacity(summaries.len());
        for summary in &summaries {
            match self.get_conversation(&summary.id).await {
                Ok(tree) => trees.push(tree),
                Err(err) => {
                    tracing::debug!(
                        conv_id = %summary.id,
                        error = %err,
                        "Skipping unreadable conversation during /insights"
                    );
                }
            }
        }
        let report = SessionInsightsReport::analyze(&trees);
        let mut output = report.format_markdown();
        if html {
            let html_path = resolve_confined_write_target(&self.workdir(), INSIGHTS_HTML_REL_PATH)?;
            if let Some(parent) = html_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&html_path, report.render_html_report())?;
            output.push_str("\nHTML report written to `");
            output.push_str(&html_path.display().to_string());
            output.push_str("`.");
        }
        Ok(SlashCommandOutcome::Message(output))
    }

    /// Handles `/loop <interval> <prompt> | list | stop [id|all]` using the in-memory session loop
    /// registry plus a lightweight background ticker task.
    pub(crate) async fn handle_loop_command(
        &self,
        conv_id: &ConversationId,
        raw_args: &str,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let trimmed = raw_args.trim();
        let loops = &self.inner.subsystems.session_loops;
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
            let active = loops.list();
            if active.is_empty() {
                return Ok(SlashCommandOutcome::Message(
                    "No active session loops. Start one with `/loop 5m <prompt>`.".to_owned(),
                ));
            }
            let mut lines = vec![format!("Active session loops ({}):", active.len())];
            for item in active {
                lines.push(format!(
                    "- `{}` every {}s (runs={}): {}",
                    item.id, item.interval_secs, item.iterations_completed, item.prompt
                ));
            }
            return Ok(SlashCommandOutcome::Message(lines.join("\n")));
        }

        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or("");
        let rest = parts.next().map_or("", str::trim);

        if head.eq_ignore_ascii_case("stop") || head.eq_ignore_ascii_case("cancel") {
            if rest.is_empty() || rest.eq_ignore_ascii_case("all") {
                let count = loops.cancel_all();
                self.stop_loop_ticker_if_idle().await;
                return Ok(SlashCommandOutcome::Message(format!(
                    "Stopped {count} active session loop(s)."
                )));
            }
            let cancelled = loops.cancel(rest);
            self.stop_loop_ticker_if_idle().await;
            let msg = if cancelled {
                format!("Stopped session loop `{rest}`.")
            } else {
                format!("No active session loop with id `{rest}`.")
            };
            return Ok(SlashCommandOutcome::Message(msg));
        }

        let interval_secs = parse_loop_interval(head)?;
        if rest.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason:
                    "usage: `/loop <interval> <prompt>` (for example `/loop 5m run cargo test`)"
                        .to_owned(),
            });
        }
        let spec = loops.start(
            conv_id.clone(),
            interval_secs,
            rest,
            None,
            current_timestamp_secs(),
        )?;
        self.ensure_loop_ticker_running().await;
        Ok(SlashCommandOutcome::Message(format!(
            "Started foreground session loop `{}` (every {}s): `{}`",
            spec.id, spec.interval_secs, spec.prompt
        )))
    }

    async fn ensure_loop_ticker_running(&self) {
        let mut slot = self.inner.subsystems.loop_ticker_task.lock().await;
        if slot.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let app = self.clone();
        let handle = tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(std::time::Duration::from_secs(LOOP_TICKER_POLL_SECS));
            interval.tick().await;
            loop {
                interval.tick().await;
                if app.inner.subsystems.session_loops.list().is_empty() {
                    break;
                }
                let due = app
                    .inner
                    .subsystems
                    .session_loops
                    .due_loops(current_timestamp_secs());
                for spec in due {
                    if let Err(err) = app
                        .submit_prompt(Some(spec.conversation_id.clone()), spec.prompt.clone())
                        .await
                    {
                        tracing::warn!(
                            loop_id = %spec.id,
                            error = %err,
                            "Failed dispatching foreground /loop prompt"
                        );
                    }
                }
            }
        });
        *slot = Some(handle);
    }

    async fn stop_loop_ticker_if_idle(&self) {
        if !self.inner.subsystems.session_loops.list().is_empty() {
            return;
        }
        let mut slot = self.inner.subsystems.loop_ticker_task.lock().await;
        if let Some(handle) = slot.take() {
            handle.abort();
        }
    }

    /// Handles `/plugin [list|install|remove|enable|disable|validate] [target]` against `PluginRegistryStore`.
    pub(crate) fn handle_plugin_command(
        &self,
        subcommand: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let raw = subcommand.map_or("list", str::trim);
        let mut parts = raw.splitn(2, char::is_whitespace);
        let action = parts.next().unwrap_or("list").to_ascii_lowercase();
        let target = parts.next().map_or("", str::trim);
        let store_dir = self.store_dir();

        let map_err = |err: flm_config::PluginError| ChatError::Internal {
            details: err.to_string(),
        };

        match action.as_str() {
            "" | "list" | "ls" => {
                let store = PluginRegistryStore::load(store_dir).map_err(map_err)?;
                let records = store.list();
                if records.is_empty() {
                    return Ok(SlashCommandOutcome::Message(
                        "No plugins installed. Use `/plugin install <path-or-git-url>`.".to_owned(),
                    ));
                }
                let mut lines = vec![format!("Installed plugins ({}):", records.len())];
                for rec in records {
                    let state = if rec.enabled { "enabled" } else { "disabled" };
                    lines.push(format!(
                        "- `{}` v{} [{}] — {}",
                        rec.id, rec.manifest.version, state, rec.manifest.description
                    ));
                }
                Ok(SlashCommandOutcome::Message(lines.join("\n")))
            }
            "install" | "add" => {
                if target.is_empty() {
                    return Err(ChatError::InvalidArgument {
                        reason: "usage: `/plugin install <local-dir-or-git-url>`".to_owned(),
                    });
                }
                let mut store = PluginRegistryStore::load(store_dir).map_err(map_err)?;
                let rec = if looks_like_git_plugin_source(target) {
                    store.install_git(target, None).map_err(map_err)?
                } else {
                    store.install_local(Path::new(target)).map_err(map_err)?
                };
                self.sync_enabled_plugin_skills(&store);
                Ok(SlashCommandOutcome::Message(format!(
                    "Installed plugin `{}` v{} (`{}`).",
                    rec.id,
                    rec.manifest.version,
                    rec.install_dir.display()
                )))
            }
            "remove" | "rm" | "uninstall" => {
                if target.is_empty() {
                    return Err(ChatError::InvalidArgument {
                        reason: "usage: `/plugin remove <name>`".to_owned(),
                    });
                }
                let mut store = PluginRegistryStore::load(store_dir).map_err(map_err)?;
                let removed = store.remove(target).map_err(map_err)?;
                self.sync_enabled_plugin_skills(&store);
                let msg = if removed {
                    format!("Removed plugin `{target}`.")
                } else {
                    format!("Plugin `{target}` is not installed.")
                };
                Ok(SlashCommandOutcome::Message(msg))
            }
            "enable" | "disable" => {
                if target.is_empty() {
                    return Err(ChatError::InvalidArgument {
                        reason: format!("usage: `/plugin {action} <name>`"),
                    });
                }
                let enabled = action == "enable";
                let mut store = PluginRegistryStore::load(store_dir).map_err(map_err)?;
                let changed = store.set_enabled(target, enabled).map_err(map_err)?;
                self.sync_enabled_plugin_skills(&store);
                let verb = if enabled { "Enabled" } else { "Disabled" };
                let msg = if changed {
                    format!("{verb} plugin `{target}`.")
                } else {
                    format!("Plugin `{target}` is not installed.")
                };
                Ok(SlashCommandOutcome::Message(msg))
            }
            "validate" | "check" => {
                let path = if target.is_empty() {
                    self.workdir()
                } else {
                    Path::new(target).to_path_buf()
                };
                let report = validate_plugin_dir(&path);
                let status = if report.valid { "VALID" } else { "INVALID" };
                let mut lines = vec![format!(
                    "Plugin `{}`: **{status}** ({} skills, {} commands, {} agents).",
                    path.display(),
                    report.discovered_skills,
                    report.discovered_commands,
                    report.discovered_agents
                )];
                for issue in &report.issues {
                    let sev = match issue.severity {
                        PluginValidationSeverity::Error => "error",
                        PluginValidationSeverity::Warning => "warn",
                    };
                    lines.push(format!("- [{sev}] {}: {}", issue.code, issue.message));
                }
                Ok(SlashCommandOutcome::Message(lines.join("\n")))
            }
            other => Err(ChatError::InvalidArgument {
                reason: format!(
                    "unknown `/plugin` action '{other}': expected list, install, remove, enable, disable, or validate"
                ),
            }),
        }
    }

    fn sync_enabled_plugin_skills(&self, store: &PluginRegistryStore) {
        let bundle = store.collect_enabled_assets();
        {
            let mut loader = self
                .inner
                .subsystems
                .skill_loader
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            loader.set_extra_skill_dirs(bundle.skill_dirs);
        }
        let reloaded =
            self.discover_zone_0c_skills(self.inner.backend.caps().max_context_length.get());
        tracing::debug!(
            skills = reloaded.injected_skills.len(),
            "Refreshed skill loader from enabled plugins"
        );
    }

    /// Handles `/recap` by summarizing the active conversation tree.
    pub(crate) async fn handle_recap_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let tree = self.get_conversation(conv_id).await?;
        let recap = SessionRecap::from_tree(&tree);
        Ok(SlashCommandOutcome::Message(recap.format_recap()))
    }

    /// Handles `/remote-control [start|stop|status]` by spawning or stopping a real loopback
    /// [`UniversalPeerNode`] HTTP server wired to the shared [`RemoteControlSessionState`].
    pub(crate) async fn handle_remote_control_command(
        &self,
        conv_id: &ConversationId,
        action: Option<&str>,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let mode = action
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("start")
            .to_ascii_lowercase();
        let rc = &self.inner.subsystems.remote_control;
        match mode.as_str() {
            "start" | "rotate" => {
                let host_label = self
                    .workdir()
                    .file_name()
                    .and_then(|n| n.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(DEFAULT_HOST_LABEL)
                    .to_owned();
                let addr = {
                    let mut srv_slot = self.inner.subsystems.remote_control_server.lock().await;
                    if let Some((existing_addr, ref handle)) = *srv_slot
                        && !handle.is_finished()
                    {
                        existing_addr
                    } else {
                        let rc_handle = RemoteControlHandle::for_chat_app(self.clone());
                        let router = build_remote_control_router(rc_handle);
                        let listener =
                            tokio::net::TcpListener::bind("127.0.0.1:0")
                                .await
                                .map_err(|err| ChatError::Io {
                                    details: format!(
                                        "failed binding remote-control HTTP listener: {err}"
                                    ),
                                })?;
                        let bound_addr = listener.local_addr().map_err(|err| ChatError::Io {
                            details: format!("failed reading remote-control local_addr: {err}"),
                        })?;
                        let handle = tokio::spawn(async move {
                            if let Err(err) = axum::serve(listener, router).await {
                                tracing::warn!(error = %err, "Remote Control HTTP server exited");
                            }
                        });
                        *srv_slot = Some((bound_addr, handle));
                        bound_addr
                    }
                };
                let bind_url = format!("http://{addr}");
                let pairing = rc.start_session(&host_label, &bind_url, Some(conv_id.clone()))?;
                Ok(SlashCommandOutcome::Message(format!(
                    "Remote Control active for `{}` at `{}` (verification code `{}`).\n\n{}",
                    pairing.host_label,
                    pairing.bind_url,
                    pairing.verification_code,
                    pairing.pairing_card
                )))
            }
            "status" => {
                let st = rc.status();
                if !st.active {
                    return Ok(SlashCommandOutcome::Message(
                        "Remote Control is inactive. Run `/remote-control start` to pair a client."
                            .to_owned(),
                    ));
                }
                Ok(SlashCommandOutcome::Message(format!(
                    "Remote Control active on `{}` (`{}`): {} connected client(s), {} pending approval(s).",
                    st.host_label, st.bind_url, st.connected_clients, st.pending_approvals_count
                )))
            }
            "stop" | "off" => {
                rc.stop_session();
                let mut srv_slot = self.inner.subsystems.remote_control_server.lock().await;
                let existing = srv_slot.take();
                drop(srv_slot);
                if let Some((_addr, handle)) = existing {
                    handle.abort();
                }
                Ok(SlashCommandOutcome::Message(
                    "Remote Control stopped, HTTP listener closed, and bearer token revoked."
                        .to_owned(),
                ))
            }
            other => Err(ChatError::InvalidArgument {
                reason: format!(
                    "unknown `/remote-control` action '{other}': expected start, status, or stop"
                ),
            }),
        }
    }

    /// Handles `/retro` (and alias `/learn`) by distilling measured session friction alongside
    /// the built-in `session_retro` workflow checklist.
    pub(crate) async fn handle_retro_command(
        &self,
        conv_id: &ConversationId,
    ) -> Result<SlashCommandOutcome, ChatError> {
        let tree = self.get_conversation(conv_id).await?;
        let insights = SessionInsightsReport::analyze(std::slice::from_ref(&tree));
        let mut msg = String::from(
            "### Session Retrospective (`/retro`)\n\
             Distill durable lessons from this session into `CLAUDE.md` / `.claude/rules/*.md` or `.flm/memory/`:\n\
             1. Capture concrete root causes of repeated tool failures or user corrections.\n\
             2. Promote recurring multi-step procedures into `.flm/skills/<name>/SKILL.md` via `/create-skill`.\n\
             3. Keep rules concise and verifiable; never record ephemeral state.\n\n",
        );
        msg.push_str(&insights.format_markdown());
        Ok(SlashCommandOutcome::Message(msg))
    }
}
