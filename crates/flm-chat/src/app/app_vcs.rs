//! Jujutsu VCS workspace integration extensions for [`ChatApp`].
//!
//! Provides conversation tree ↔ workspace checkout synchronization, subagent swarm merges,
//! and conflict resolution event broadcasting (`docs/agent/jj_workspace_vcs.md` §5–§6).

use std::sync::Arc;

use tokio::sync::RwLock;

use crate::{
    app::ChatApp,
    error::ChatError,
    events::ChatEvent,
    tree::ConversationTree,
    types::{BranchId, ConversationId, MessageId},
};

impl ChatApp {
    /// Returns the currently active workspace root directory, reflecting any dynamic switch
    /// performed via [`Self::set_active_workspace_root`].
    #[must_use]
    pub async fn active_workspace_dir(&self) -> std::path::PathBuf {
        let active_ws = self.inner.policy.read().await.active_workspace.clone();
        if let Some(active) = active_ws {
            return active;
        }
        if let Some(root) = self.inner.tools().effective_workspace_root() {
            return root;
        }
        self.workdir()
    }

    /// Retargets the active workspace root (`FsSandbox`, `WorkspaceContext`, `ShellTool`,
    /// `LspTool`, `WebViewInspectTool`, `PlanEnterTool`, `ReadSkillTool`, `Policy.active_workspace`,
    /// `TerminalSessionHub`, and `JjWorkspaceEngine`) to the registered root identified by `root_id`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `root_id` does not exist, is a non-walkable platform document tree,
    /// or cannot be bound as a sandboxed filesystem root.
    pub async fn set_active_workspace_root(
        &self,
        root_id: &str,
    ) -> Result<std::path::PathBuf, ChatError> {
        let trimmed_id = root_id.trim();
        if trimmed_id.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "workspace root_id must not be empty".to_owned(),
            });
        }
        let service = crate::workspace::WorkspaceService::new(
            self.workdir(),
            flm_config::workspace::WorkspaceRootsConfig::path_in(self.store_dir()),
        )
        .map_err(|err| ChatError::Io {
            details: err.to_string(),
        })?;
        let roots = service.roots().map_err(|err| ChatError::Io {
            details: err.to_string(),
        })?;
        let matched = roots
            .into_iter()
            .find(|r| r.id == trimmed_id)
            .ok_or_else(|| ChatError::InvalidArgument {
                reason: format!("workspace root not found: '{trimmed_id}'"),
            })?;
        if matched.access == crate::workspace::WorkspaceRootAccess::PlatformDocumentTree {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "workspace root '{trimmed_id}' is a platform document tree and cannot be bound as a native agent workdir"
                ),
            });
        }
        let target_path = std::path::PathBuf::from(&matched.path_or_uri);
        if trimmed_id == crate::workspace::SANDBOX_WORKSPACE_ROOT_ID
            && !target_path.exists()
            && let Err(err) = std::fs::create_dir_all(&target_path)
        {
            tracing::warn!(
                path = %target_path.display(),
                error = %err,
                "failed creating sandbox root while switching workspace"
            );
        }
        let canonical_target =
            flm_config::security::canonicalize_clean(&target_path).map_err(|err| {
                ChatError::Io {
                    details: format!(
                        "failed to resolve workspace root '{}' ({}): {err}",
                        trimmed_id,
                        target_path.display()
                    ),
                }
            })?;
        if !canonical_target.is_dir() {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "workspace root '{}' is not a directory",
                    canonical_target.display()
                ),
            });
        }

        let updated_policy = {
            let mut policy_guard = self.inner.policy.write().await;
            policy_guard.set_active_workspace(Some(canonical_target.clone()));
            policy_guard.clone()
        };

        let ws_ctx =
            flm_agent::WorkspaceContext::new(&canonical_target).map_err(|err| ChatError::Io {
                details: format!(
                    "failed creating WorkspaceContext for '{}': {err}",
                    canonical_target.display()
                ),
            })?;
        let shared_ws_ctx = flm_agent::SharedWorkspaceContext::new(ws_ctx);

        let sandbox =
            flm_agent::tools::FsSandbox::new(&canonical_target).map_err(|err| ChatError::Io {
                details: format!(
                    "failed initializing FsSandbox for '{}': {err}",
                    canonical_target.display()
                ),
            })?;
        sandbox.set_policy(updated_policy.clone());

        let mut agent_cfg = self.config_snapshot();
        agent_cfg.sandbox.app_local_root = canonical_target.to_string_lossy().into_owned();
        agent_cfg.execution.default_mode = updated_policy.execution_mode;

        let discovered_skills = self
            .inner
            .subsystems
            .skill_loader
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .discover_workspace_skills(&canonical_target)
            .len();
        tracing::debug!(root = %canonical_target.display(), skills = discovered_skills, "refreshed workspace skill loader");

        {
            let mut next_reg = (*self.inner.tools()).clone();
            next_reg.set_policy(updated_policy.clone());
            next_reg.set_workspace_context(shared_ws_ctx.clone());
            next_reg.register_fs_tools(sandbox);

            let terminal_sink: Arc<dyn flm_agent::TerminalExecutionSink> =
                self.inner.terminal_hub.clone();
            let shell = flm_agent::ShellTool::new(agent_cfg)
                .with_workspace_context(shared_ws_ctx)
                .with_workspace_root(canonical_target.clone())
                .with_default_cwd(canonical_target.clone())
                .with_execution_mode(updated_policy.execution_mode)
                .with_execution_control(next_reg.execution_control().clone())
                .with_terminal_sink(terminal_sink);
            next_reg.register_shell_tool(shell);

            let mut read_skill = flm_agent::tools::ReadSkillTool::from_shared_loader(
                Arc::clone(&self.inner.subsystems.skill_loader),
                canonical_target.clone(),
            )
            .with_consents(Arc::clone(&self.inner.subsystems.skill_consents));
            if let Some(disc_arc) = next_reg.get(&flm_agent::ToolName::new(
                flm_agent::names::TOOL_NAME_DISCOVER_TOOLS,
            )) && let Some(disc) = disc_arc
                .as_any()
                .and_then(|a| a.downcast_ref::<flm_agent::tools::DiscoverToolsTool>())
            {
                read_skill = read_skill.with_group_state(disc.state().clone());
            }
            if let Err(err) = next_reg.register_or_replace_llm_tool(read_skill) {
                tracing::warn!(error = %err, "failed rebinding read_skill on workspace switch");
            }

            self.inner
                .execution_context
                .subagent_supervisor
                .set_parent_registry(next_reg.clone());
            let mut tools_guard = self
                .inner
                .tools
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *tools_guard = Arc::new(next_reg);
        }

        {
            if let Err(err) = self.inner.terminal_hub.shared_cwd().set(&canonical_target) {
                tracing::debug!(
                    target = %canonical_target.display(),
                    error = %err,
                    "retargeting active terminal session to switched workspace root"
                );
            }
            let active_session_arc = self.inner.terminal_hub.active_session();
            let mut session_guard = active_session_arc
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            let prev_kind = session_guard.kind();
            let prev_engine = session_guard.engine_kind();
            let mut rebound = crate::terminal::UserTerminalSession::open(
                crate::terminal::TerminalId::new(crate::terminal::DEFAULT_WORKSPACE_TERMINAL_ID),
                prev_kind,
                crate::terminal::SharedWorkspaceCwd::new(&canonical_target),
                Some(self.store_dir().to_path_buf()),
            );
            if prev_engine != rebound.engine_kind()
                && let Err(err) = rebound.switch_engine(prev_engine)
            {
                tracing::debug!(
                    engine = %prev_engine,
                    error = %err,
                    "keeping default terminal engine after workspace root switch"
                );
            }
            *session_guard = rebound;
        }

        let target_str = canonical_target.to_string_lossy().into_owned();
        match flm_vcs::JjWorkspaceEngine::new_native_colocated(
            &target_str,
            flm_agent::tools::python_stdlib::VIRTUAL_WORKSPACE_ROOT,
        ) {
            Ok(engine) => {
                self.attach_workspace_vcs(engine).await;
            }
            Err(err) => {
                tracing::warn!(
                    path = %canonical_target.display(),
                    error = %err,
                    "failed attaching JjWorkspaceEngine for switched workspace root; detaching stale VCS"
                );
                if let Some(detached) = self.detach_workspace_vcs().await {
                    tracing::debug!(
                        root = %detached.workspace_root(),
                        "detached stale JjWorkspaceEngine after switch error"
                    );
                }
            }
        }

        crate::turn_prompt::bump_runtime_prompt_epoch();
        tracing::info!(
            root_id = trimmed_id,
            path = %canonical_target.display(),
            "retargeted active agent workspace root"
        );
        Ok(canonical_target)
    }

    /// Reverts a single file (`rel_path`) to its state prior to the latest modification using
    /// [`flm_vcs::JjWorkspaceEngine::restore_paths`], without rolling back unrelated files or chat turns.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `rel_path` is invalid, no VCS engine is attached, no prior revision
    /// differs for `rel_path`, or disk restoration fails.
    pub async fn revert_workspace_file(&self, rel_path: &str) -> Result<Vec<String>, ChatError> {
        let trimmed = rel_path.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(ChatError::InvalidArgument {
                reason: "revert file path must be non-empty and valid".to_owned(),
            });
        }
        let mut guard = self.inner.workspace_vcs.write().await;
        let engine = guard.as_mut().ok_or_else(|| ChatError::Vcs {
            details: "no workspace VCS engine attached".to_owned(),
        })?;
        let ws_root = engine.workspace_root().to_owned();
        let stripped = trimmed
            .strip_prefix("opfs://workspace/")
            .or_else(|| trimmed.strip_prefix("/workspace/"))
            .unwrap_or(trimmed);
        let canon_vfs =
            flm_box::normalize_vfs_path(&ws_root, stripped).map_err(|err| ChatError::Vcs {
                details: format!("invalid workspace path '{trimmed}': {err}"),
            })?;
        let head_id = engine.jj_commit_id().clone();
        let head_node = engine
            .get_commit(&head_id)
            .cloned()
            .ok_or_else(|| ChatError::Vcs {
                details: format!("active VCS head commit '{}' not found", head_id.as_str()),
            })?;

        let disk_bytes = match engine.vfs().read_file(&canon_vfs) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::trace!(path = %canon_vfs, error = %err, "revert target absent on disk");
                None
            }
        };
        let head_bytes: Option<&[u8]> = head_node
            .tree
            .files
            .get(&canon_vfs)
            .map(std::ops::Deref::deref);
        let restore_from = if disk_bytes.as_deref() == head_bytes {
            let mut cursor = Some(head_id);
            let mut visited = std::collections::BTreeSet::new();
            let mut found_parent = None;
            while let Some(cid) = cursor {
                if !visited.insert(cid.clone()) {
                    break;
                }
                let Some(node) = engine.get_commit(&cid) else {
                    break;
                };
                let Some(parent_id) = node.parents.first().cloned() else {
                    break;
                };
                let Some(parent_node) = engine.get_commit(&parent_id) else {
                    break;
                };
                if parent_node.tree.files.get(&canon_vfs) != node.tree.files.get(&canon_vfs) {
                    found_parent = Some(parent_id);
                    break;
                }
                cursor = Some(parent_id);
            }
            found_parent
        } else {
            Some(head_id)
        };

        let target_commit = restore_from.ok_or_else(|| ChatError::Vcs {
            details: format!("no previous revision found to revert for '{trimmed}'"),
        })?;
        let restored = engine.restore_paths(&[canon_vfs], &target_commit)?;
        drop(guard);
        Ok(restored)
    }

    /// Attaches a [`flm_vcs::JjWorkspaceEngine`] to the chat application instance.
    pub async fn attach_workspace_vcs(&self, engine: flm_vcs::JjWorkspaceEngine) {
        let mut guard = self.inner.workspace_vcs.write().await;
        *guard = Some(engine);
    }

    /// Detaches and returns the currently active [`flm_vcs::JjWorkspaceEngine`], if any.
    pub async fn detach_workspace_vcs(&self) -> Option<flm_vcs::JjWorkspaceEngine> {
        let mut guard = self.inner.workspace_vcs.write().await;
        guard.take()
    }

    /// Returns a reference to the thread-safe workspace VCS engine handle.
    #[must_use]
    pub fn workspace_vcs(&self) -> &Arc<RwLock<Option<flm_vcs::JjWorkspaceEngine>>> {
        &self.inner.workspace_vcs
    }

    /// Traverses ancestors of `start_id` in the conversation tree looking for the nearest
    /// non-empty recorded Jujutsu commit identifier.
    #[must_use]
    pub fn find_ancestor_commit_id(
        tree: &ConversationTree,
        start_id: &MessageId,
    ) -> Option<String> {
        let mut current = Some(start_id);
        while let Some(id) = current {
            if let Some(node) = tree.nodes.get(id) {
                if let Some(commit_id) = node.jj_commit_id()
                    && !commit_id.trim().is_empty()
                {
                    return Some(commit_id.to_owned());
                }
                current = node.message.meta.parent.as_ref();
            } else {
                break;
            }
        }
        None
    }

    /// Checks out the specified commit snapshot in the attached workspace engine, updating
    /// the physical or virtual working copy files.
    ///
    /// # Errors
    /// Returns [`ChatError`] if workspace checkout fails.
    pub async fn checkout_workspace_commit(&self, commit_id: &str) -> Result<(), ChatError> {
        let mut guard = self.inner.workspace_vcs.write().await;
        if let Some(engine) = guard.as_mut() {
            let cid = flm_vcs::CommitId(commit_id.to_owned());
            let snapshot = engine.checkout_commit(&cid)?;
            tracing::debug!(
                commit_id,
                file_count = snapshot.files.len(),
                "checked out workspace snapshot commit"
            );
        }
        drop(guard);
        Ok(())
    }

    /// Synchronizes the workspace working copy to match the commit snapshot associated with
    /// the conversation tree's active cursor node.
    pub(crate) async fn sync_workspace_to_tree_cursor(
        &self,
        tree: &ConversationTree,
    ) -> Result<(), ChatError> {
        if let Some(cursor_id) = &tree.cursor {
            self.sync_workspace_to_node(tree, cursor_id).await
        } else {
            Ok(())
        }
    }

    /// Synchronizes the workspace working copy to match the nearest commit snapshot of `node_id`.
    pub(crate) async fn sync_workspace_to_node(
        &self,
        tree: &ConversationTree,
        node_id: &MessageId,
    ) -> Result<(), ChatError> {
        if let Some(commit_id) = Self::find_ancestor_commit_id(tree, node_id) {
            self.checkout_workspace_commit(&commit_id).await
        } else {
            Ok(())
        }
    }

    /// Switches the active conversation branch and restores working copy files to that branch.
    ///
    /// # Errors
    /// Returns [`ChatError`] if target branch does not exist or checkout fails.
    pub async fn checkout_branch(
        &self,
        conv: &ConversationId,
        branch: &BranchId,
    ) -> Result<(), ChatError> {
        self.switch_branch(conv, branch).await
    }

    /// Merges subagent swarm commits into the workspace over a base commit, broadcasting
    /// [`ChatEvent::ConflictResolutionRequired`] if overlapping conflicts occur.
    ///
    /// # Errors
    /// Returns [`ChatError`] if no VCS engine is attached or the algebraic merge fails.
    pub async fn merge_subagent_swarm_commits(
        &self,
        conv_id: &ConversationId,
        base_commit: &flm_vcs::CommitId,
        subagent_commits: &[flm_vcs::CommitId],
    ) -> Result<(flm_vcs::CommitId, Option<flm_vcs::ConflictResolutionCard>), ChatError> {
        let mut guard = self.inner.workspace_vcs.write().await;
        let engine = guard.as_mut().ok_or_else(|| ChatError::Vcs {
            details: "no workspace VCS engine attached".to_owned(),
        })?;

        let (merged_commit_id, outcome) =
            engine.merge_subagent_commits(base_commit, subagent_commits)?;
        drop(guard);

        if let Some(ref conflict_card) = outcome.conflict_card {
            let event = ChatEvent::ConflictResolutionRequired(conflict_card.clone());
            match self.inner.event_tx.send(event) {
                Ok(receiver_count) => {
                    tracing::debug!(
                        conversation = %conv_id,
                        receiver_count,
                        "broadcasted conflict resolution required event"
                    );
                }
                Err(send_err) => {
                    tracing::debug!(
                        conversation = %conv_id,
                        error = %send_err,
                        "no active subscribers for conflict resolution event"
                    );
                }
            }
        }

        Ok((merged_commit_id, outcome.conflict_card))
    }

    /// Merges subagent swarm commits and returns the resulting merge commit ID.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the swarm merge operation fails.
    pub async fn complete_subagent_swarm(
        &self,
        conv_id: &ConversationId,
        base_commit: &flm_vcs::CommitId,
        subagent_commits: &[flm_vcs::CommitId],
    ) -> Result<flm_vcs::CommitId, ChatError> {
        let (merged_cid, conflict_card_opt) = self
            .merge_subagent_swarm_commits(conv_id, base_commit, subagent_commits)
            .await?;
        if conflict_card_opt.is_some() {
            tracing::warn!(
                conversation = %conv_id,
                "subagent swarm completed with unresolved merge conflicts"
            );
        }
        Ok(merged_cid)
    }

    /// Queries the reverse-chronological [`flm_vcs::FileProvenanceEvent`] commit history for `path`
    /// from the attached [`flm_vcs::JjWorkspaceEngine`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if no VCS engine is attached or the provenance query fails.
    pub async fn file_provenance_history(
        &self,
        path: &str,
    ) -> Result<Vec<flm_vcs::FileProvenanceEvent>, ChatError> {
        let guard = self.inner.workspace_vcs.read().await;
        let res = match guard.as_ref() {
            Some(engine) => engine
                .file_provenance_history(path)
                .map_err(ChatError::from),
            None => Err(ChatError::Vcs {
                details: "no workspace VCS engine attached".to_owned(),
            }),
        };
        drop(guard);
        res
    }

    /// Computes 1-indexed line-level [`flm_vcs::FileLineBlame`] attribution for `path`
    /// across the attached [`flm_vcs::JjWorkspaceEngine`] commit DAG.
    ///
    /// # Errors
    /// Returns [`ChatError`] if no VCS engine is attached or the blame query fails.
    pub async fn blame_file(&self, path: &str) -> Result<Vec<flm_vcs::FileLineBlame>, ChatError> {
        let guard = self.inner.workspace_vcs.read().await;
        let res = match guard.as_ref() {
            Some(engine) => engine.blame_file(path).map_err(ChatError::from),
            None => Err(ChatError::Vcs {
                details: "no workspace VCS engine attached".to_owned(),
            }),
        };
        drop(guard);
        res
    }

    /// Stamps the active Jujutsu workspace lineage onto a conversation tree node.
    pub async fn stamp_node_vcs_lineage(&self, tree: &mut ConversationTree, node_id: &MessageId) {
        if let Some(guard) = self.inner.workspace_vcs.read().await.as_ref() {
            let lineage = guard.current_lineage();
            if let Some(node) = tree.nodes.get_mut(node_id) {
                node.message.meta.jj_change_id = Some(lineage.jj_change_id.0);
                node.message.meta.jj_commit_id = Some(lineage.jj_commit_id.0);
                node.message.meta.jj_op_id = Some(lineage.jj_op_id.0);
            }
        }
    }

    /// Returns the `<workdir>/.flm/worktrees` directory used for per-session worktree isolation (`L131.D.1`).
    #[must_use]
    pub fn worktrees_root_dir(&self) -> std::path::PathBuf {
        self.workdir().join(".flm").join("worktrees")
    }

    /// Returns the currently active per-session worktree directory if one is selected (`L131.D.1`).
    #[must_use]
    pub fn active_session_worktree(&self) -> Option<std::path::PathBuf> {
        let marker = self.workdir().join(".flm").join("active_worktree.txt");
        match std::fs::read_to_string(&marker) {
            Ok(content) => {
                let trimmed = content.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    let candidate = std::path::PathBuf::from(trimmed);
                    if candidate.starts_with(self.worktrees_root_dir()) && candidate.is_dir() {
                        Some(candidate)
                    } else {
                        None
                    }
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "active_worktree.txt not present");
                None
            }
        }
    }

    /// Creates or switches to an isolated per-session worktree under `<base_workdir>/.flm/worktrees/<name>` (`L131.D.1`).
    ///
    /// Attempts `git worktree add` first when `base_workdir` is a Git repository with a valid `HEAD`,
    /// falling back to a clean workspace file snapshot when `git worktree` is unavailable.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `name` is empty or filesystem creation fails.
    pub fn materialize_session_worktree(
        base_workdir: &std::path::Path,
        name: &str,
    ) -> Result<std::path::PathBuf, ChatError> {
        let sanitized: String = name
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if sanitized.is_empty() {
            return Err(ChatError::Internal {
                details: "worktree name must contain at least one alphanumeric character"
                    .to_owned(),
            });
        }
        let flm_dir = base_workdir.join(".flm");
        let wt_root = flm_dir.join("worktrees");
        std::fs::create_dir_all(&wt_root)?;
        let wt_dir = wt_root.join(&sanitized);
        if !wt_dir.exists() {
            let branch_name = format!("flm-wt-{sanitized}");
            let git_added = match std::process::Command::new("git")
                .arg("-C")
                .arg(base_workdir)
                .args(["worktree", "add", "-B", &branch_name])
                .arg(&wt_dir)
                .arg("HEAD")
                .output()
            {
                Ok(out) if out.status.success() && wt_dir.exists() => true,
                Ok(_) => false,
                Err(err) => {
                    tracing::debug!(error = %err, "git worktree add invocation failed; falling back to snapshot copy");
                    false
                }
            };
            if !git_added {
                std::fs::create_dir_all(&wt_dir)?;
                copy_worktree_snapshot_recursive(base_workdir, &wt_dir);
            }
        }
        let marker = flm_dir.join("active_worktree.txt");
        std::fs::write(&marker, wt_dir.to_string_lossy().as_bytes())?;
        Ok(wt_dir)
    }

    /// Creates or switches to a named session worktree for this `ChatApp` (`L131.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if worktree creation fails.
    pub fn create_or_switch_session_worktree(
        &self,
        name: &str,
    ) -> Result<std::path::PathBuf, ChatError> {
        let base_workdir = self.workdir();
        Self::materialize_session_worktree(&base_workdir, name)
    }

    /// Lists all isolated session worktrees under `<workdir>/.flm/worktrees` (`L131.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading the worktrees directory fails.
    pub fn list_session_worktrees(&self) -> Result<Vec<String>, ChatError> {
        let wt_root = self.worktrees_root_dir();
        if !wt_root.exists() {
            return Ok(Vec::new());
        }
        let mut names = Vec::new();
        for entry_res in std::fs::read_dir(&wt_root)? {
            let entry = entry_res?;
            if entry.path().is_dir() {
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        names.sort();
        Ok(names)
    }

    /// Removes a named session worktree under `<workdir>/.flm/worktrees/<name>` (`L131.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if directory removal fails.
    pub fn remove_session_worktree(&self, name: &str) -> Result<bool, ChatError> {
        let sanitized: String = name
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if sanitized.is_empty() {
            return Ok(false);
        }
        let wt_dir = self.worktrees_root_dir().join(&sanitized);
        if !wt_dir.exists() {
            return Ok(false);
        }
        if let Err(err) = std::process::Command::new("git")
            .arg("-C")
            .arg(self.workdir())
            .args(["worktree", "remove", "--force"])
            .arg(&wt_dir)
            .output()
        {
            tracing::debug!(error = %err, "git worktree remove skipped");
        }
        let was_active = self.active_session_worktree().as_deref() == Some(wt_dir.as_path());
        if wt_dir.exists() {
            std::fs::remove_dir_all(&wt_dir)?;
        }
        if was_active {
            let marker = self.workdir().join(".flm").join("active_worktree.txt");
            if let Err(err) = std::fs::remove_file(&marker) {
                tracing::debug!(error = %err, "Failed removing active_worktree.txt");
            }
        }
        Ok(true)
    }

    /// Executes `/worktree [create|list|switch|remove|status] [name]` (`L131.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if creating, listing, or removing the worktree fails.
    pub fn handle_worktree_slash_command(
        &self,
        raw_cmd: &str,
    ) -> Result<crate::slash_commands::SlashCommandOutcome, ChatError> {
        use crate::slash_commands::SlashCommandOutcome;
        let parts: Vec<&str> = raw_cmd.split_whitespace().collect();
        let sub = parts.get(1).copied().unwrap_or("status");
        match sub {
            "status" | "list" | "ls" => {
                let list = self.list_session_worktrees()?;
                let active = self.active_session_worktree().map_or_else(
                    || self.workdir().display().to_string(),
                    |p| p.display().to_string(),
                );
                Ok(SlashCommandOutcome::Message(format!(
                    "Active worktree: `{active}` (isolated worktrees: {list:?})"
                )))
            }
            "create" | "switch" | "checkout" | "new" => {
                let Some(name) = parts.get(2).copied() else {
                    return Ok(SlashCommandOutcome::Message(
                        "Usage: /worktree create <name> | /worktree switch <name> | /worktree list | /worktree remove <name>".to_owned(),
                    ));
                };
                let wt_dir = self.create_or_switch_session_worktree(name)?;
                Ok(SlashCommandOutcome::Message(format!(
                    "Switched to isolated session worktree `{name}` at `{}`.",
                    wt_dir.display()
                )))
            }
            "remove" | "rm" | "delete" => {
                let Some(name) = parts.get(2).copied() else {
                    return Ok(SlashCommandOutcome::Message(
                        "Usage: /worktree remove <name>".to_owned(),
                    ));
                };
                let removed = self.remove_session_worktree(name)?;
                Ok(SlashCommandOutcome::Message(format!(
                    "Removed session worktree `{name}` (removed={removed})."
                )))
            }
            other => {
                let wt_dir = self.create_or_switch_session_worktree(other)?;
                Ok(SlashCommandOutcome::Message(format!(
                    "Switched to isolated session worktree `{other}` at `{}`.",
                    wt_dir.display()
                )))
            }
        }
    }
}

/// Begins an attributed Jujutsu snapshot-sandwich tool step (`L64.5` / `L64.10`) if a
/// [`flm_vcs::JjWorkspaceEngine`] is attached to `app`.
pub(crate) async fn begin_attributed_tool_step(
    app: &crate::app::ChatAppInner,
    conv_id: &ConversationId,
    turn_id: &crate::types::TurnId,
    tool_name: &flm_agent::ToolName,
    tool_call_id: &flm_agent::ToolCallId,
    tool_args: &serde_json::Value,
) -> Option<flm_vcs::TurnVcsGuard> {
    let (actor_kind, agent_id, agent_role) =
        if let Some(scoped) = flm_agent::tools::fs::current_scoped_file_actor() {
            let kind = if scoped.agent_id == flm_agent::tools::fs::ledger::DEFAULT_MAIN_AGENT_ID {
                flm_vcs::VcsActorKind::PrimaryAgent
            } else {
                flm_vcs::VcsActorKind::Subagent
            };
            let role = match scoped.agent_role {
                Some(r) => r,
                None => "Primary Agent".to_owned(),
            };
            (kind, scoped.agent_id, role)
        } else {
            (
                flm_vcs::VcsActorKind::PrimaryAgent,
                "primary-agent".to_owned(),
                "Primary Agent".to_owned(),
            )
        };
    let attribution = flm_vcs::VcsAttribution::from_tool_invocation(
        actor_kind,
        agent_id,
        agent_role,
        (Some(conv_id.to_string()), Some(turn_id.to_string())),
        tool_name.as_str(),
        tool_call_id.to_string(),
        tool_args,
    );
    let step_res = {
        let mut guard = app.workspace_vcs.write().await;
        let res = guard
            .as_mut()
            .map(|engine| engine.begin_tool_step_with_attribution(Some(attribution)));
        drop(guard);
        res?
    };
    match step_res {
        Ok(step_guard) => Some(step_guard),
        Err(err) => {
            tracing::debug!(error = %err, "workspace_vcs begin_tool_step_with_attribution failed");
            None
        }
    }
}

/// Finishes an attributed Jujutsu snapshot-sandwich tool step (`L64.5` / `L64.10`), committing
/// any workspace file creations or edits made by the tool or subprocess and stamping the updated
/// `(jj_change_id, jj_commit_id, jj_op_id)` lineage onto the active node in `tree`.
pub(crate) async fn finish_attributed_tool_step(
    app: &crate::app::ChatAppInner,
    tree: &mut ConversationTree,
    step_guard: Option<flm_vcs::TurnVcsGuard>,
) -> Option<flm_vcs::WorkspaceDiffSummary> {
    let step_guard = step_guard?;
    let step_res = {
        let mut guard = app.workspace_vcs.write().await;
        let res = guard
            .as_mut()
            .map(|engine| engine.finish_tool_step(&step_guard));
        drop(guard);
        res?
    };
    match step_res {
        Ok(summary) => {
            if let Some(cursor_id) = tree.cursor.clone()
                && let Some(node) = tree.nodes.get_mut(&cursor_id)
            {
                node.message.meta.jj_change_id = Some(summary.change_id.0.clone());
                node.message.meta.jj_commit_id = Some(summary.commit_after.0.clone());
                node.message.meta.jj_op_id = Some(summary.op_after.0.clone());
            }
            let diff_summary = crate::commands::rewind::TurnDiffSummary::from_workspace_diff(
                tree.cursor.clone(),
                &summary,
            );
            crate::commands::rewind::with_conversation_redo_stack(&tree.conversation_id, |stack| {
                stack.record_turn_completion(tree.cursor.clone(), step_guard, diff_summary);
            });
            Some(summary)
        }
        Err(err) => {
            tracing::debug!(error = %err, "workspace_vcs finish_tool_step failed");
            None
        }
    }
}

fn copy_worktree_snapshot_recursive(src_dir: &std::path::Path, dst_dir: &std::path::Path) {
    let entries = match std::fs::read_dir(src_dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(
                error = %err,
                src = %src_dir.display(),
                "Failed reading directory for worktree snapshot"
            );
            return;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading workspace dir entry for worktree");
                continue;
            }
        };
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        if matches!(name_str.as_ref(), ".flm" | ".git" | ".jj" | "target") {
            continue;
        }
        let src_path = entry.path();
        let meta = match std::fs::symlink_metadata(&src_path) {
            Ok(meta) => meta,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    src = %src_path.display(),
                    "Failed reading symlink_metadata for worktree snapshot"
                );
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let dst_path = dst_dir.join(&file_name);
        if meta.is_dir() {
            if let Err(err) = std::fs::create_dir_all(&dst_path) {
                tracing::debug!(
                    error = %err,
                    dst = %dst_path.display(),
                    "Failed creating nested directory in session worktree"
                );
                continue;
            }
            copy_worktree_snapshot_recursive(&src_path, &dst_path);
        } else if meta.is_file()
            && let Err(err) = std::fs::copy(&src_path, &dst_path)
        {
            tracing::debug!(
                error = %err,
                src = %src_path.display(),
                "Failed copying file into session worktree"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::*;

    #[cfg(unix)]
    #[test]
    fn copy_worktree_snapshot_recursive_skips_symlinks() {
        let src = tempfile::tempdir().expect("create src tempdir");
        let dst = tempfile::tempdir().expect("create dst tempdir");
        let outside = tempfile::tempdir().expect("create outside tempdir");

        let real_file = src.path().join("real.txt");
        std::fs::write(&real_file, b"hello").expect("write real.txt");

        let secret_file = outside.path().join("secret.txt");
        std::fs::write(&secret_file, b"top-secret").expect("write secret.txt");

        let file_link = src.path().join("secret_link.txt");
        std::os::unix::fs::symlink(&secret_file, &file_link).expect("create file symlink");

        let loop_link = src.path().join("loop_dir");
        std::os::unix::fs::symlink(src.path(), &loop_link).expect("create dir loop symlink");

        copy_worktree_snapshot_recursive(src.path(), dst.path());

        assert!(dst.path().join("real.txt").is_file());
        assert!(!dst.path().join("secret_link.txt").exists());
        assert!(!dst.path().join("loop_dir").exists());
    }
}
