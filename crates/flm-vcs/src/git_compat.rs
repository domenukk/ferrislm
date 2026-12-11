//! Git-to-Jujutsu (`git` -> [`JjWorkspaceEngine`]) CLI translation layer, `JjVcsBoxCommandHandler`,
//! and cross-platform repository cloning (`jj git clone` / `git clone` / `vcs_clone`).

use std::{
    collections::BTreeSet,
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use flm_box::{BoxCommandHandler, BoxEnv, BoxError, BoxVfs, CommandOutput, generate_unified_diff};

pub use crate::git_clone::{
    ClonedWorkspaceSummary, DEFAULT_BRANCH_NAME, clone_repository_into_vfs,
    clone_repository_into_vfs_with_ssh_vault, fetch_remote_files,
};
use crate::{CommitId, JjWorkspaceEngine, OperationId, VcsAttribution, VcsError};

const BRANCHES_DIR_SUBPATH: &str = ".jj/repo/store/branches";
const ACTIVE_BRANCH_FILE_SUBPATH: &str = ".jj/working_copy/active_branch";

/// [`BoxCommandHandler`] routing both `git` and `jj` shell commands in `flm-box`
/// directly through [`JjWorkspaceEngine`].
#[derive(Debug, Clone)]
pub struct JjVcsBoxCommandHandler {
    engine: Arc<Mutex<JjWorkspaceEngine>>,
}

impl JjVcsBoxCommandHandler {
    /// Creates a new `JjVcsBoxCommandHandler` wrapping `engine`.
    #[must_use]
    pub const fn new(engine: Arc<Mutex<JjWorkspaceEngine>>) -> Self {
        Self { engine }
    }

    /// Returns a reference to the shared [`JjWorkspaceEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<Mutex<JjWorkspaceEngine>> {
        &self.engine
    }
}

impl BoxCommandHandler for JjVcsBoxCommandHandler {
    fn supports(&self, applet: &str) -> bool {
        flm_box::VcsOrSshAppletKind::try_from_str(applet).is_some()
    }

    fn execute(
        &self,
        applet: &str,
        args: &[String],
        _vfs: &dyn BoxVfs,
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError> {
        let mut guard = self.engine.lock().map_err(|err| BoxError::IoError {
            path: env.cwd.clone(),
            detail: format!("vcs engine lock poisoned: {err}"),
        })?;
        guard.execute_git_or_jj(applet, args, env)
    }
}

impl JjWorkspaceEngine {
    fn branch_dir_path(&self) -> String {
        let root = self.workspace_root.trim_end_matches('/');
        if root.is_empty() {
            format!("/{BRANCHES_DIR_SUBPATH}")
        } else {
            format!("{root}/{BRANCHES_DIR_SUBPATH}")
        }
    }

    fn active_branch_file_path(&self) -> String {
        let root = self.workspace_root.trim_end_matches('/');
        if root.is_empty() {
            format!("/{ACTIVE_BRANCH_FILE_SUBPATH}")
        } else {
            format!("{root}/{ACTIVE_BRANCH_FILE_SUBPATH}")
        }
    }

    /// Returns the currently active branch name (`"main"` by default).
    #[must_use]
    pub fn active_branch_name(&self) -> String {
        match self.vfs.read_to_string(&self.active_branch_file_path()) {
            Ok(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    DEFAULT_BRANCH_NAME.to_owned()
                } else {
                    trimmed.to_owned()
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read active branch file; falling back to default branch");
                DEFAULT_BRANCH_NAME.to_owned()
            }
        }
    }

    /// Sets the active branch name and binds it to `commit_id`.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if VFS persistence fails.
    pub fn set_branch_head(&self, branch: &str, commit_id: &CommitId) -> Result<(), VcsError> {
        if branch.is_empty()
            || branch.starts_with('/')
            || branch.ends_with('/')
            || branch.starts_with('.')
            || branch.contains("..")
            || branch.contains('\\')
            || branch.contains('\0')
            || branch
                .split('/')
                .any(|seg| seg.is_empty() || seg.starts_with('.'))
        {
            return Err(VcsError::InvalidOperation {
                detail: format!("invalid branch name '{branch}'"),
            });
        }
        let branches_dir = self.branch_dir_path();
        let branch_file = format!("{branches_dir}/{branch}");
        if let Some((parent, _)) = branch_file.rsplit_once('/') {
            self.vfs.create_dir_all(parent)?;
        }
        self.vfs
            .write_file(&branch_file, format!("{}\n", commit_id.as_str()).as_bytes())?;
        self.vfs.write_file(
            &self.active_branch_file_path(),
            format!("{branch}\n").as_bytes(),
        )?;
        Ok(())
    }

    /// Resolves a branch name, `HEAD`, `HEAD~N`, `@`, `@-`, `CommitId`, or `ChangeId` to a [`CommitId`].
    #[must_use]
    pub fn resolve_revision(&self, rev: &str) -> Option<CommitId> {
        let trimmed = rev.trim();
        if trimmed.is_empty() || trimmed == "HEAD" || trimmed == "@" {
            return Some(self.current_commit_id.clone());
        }
        if trimmed == "@-" || trimmed == "HEAD^" || trimmed == "HEAD~1" {
            return self
                .commits
                .get(&self.current_commit_id)
                .and_then(|node| node.parents.first().cloned());
        }
        if let Some(steps_str) = trimmed.strip_prefix("HEAD~")
            && let Ok(steps) = steps_str.parse::<usize>()
        {
            let mut cur = self.current_commit_id.clone();
            for _ in 0..steps {
                let next = self
                    .commits
                    .get(&cur)
                    .and_then(|n| n.parents.first().cloned())?;
                cur = next;
            }
            return Some(cur);
        }

        let branch_file = format!("{}/{trimmed}", self.branch_dir_path());
        if let Some(clean) = self
            .vfs
            .read_to_string(&branch_file)
            .map_or_else(|_err| None, |s| Some(s.trim().to_owned()))
            && self.commits.contains_key(&CommitId(clean.clone()))
        {
            return Some(CommitId(clean));
        }

        self.find_commit(trimmed).map(|n| n.commit_id.clone())
    }

    /// Returns all operations in reverse chronological order (`git reflog` / `jj op log`).
    #[must_use]
    pub fn operations_history(&self) -> Vec<&crate::OperationRecord> {
        let mut ops: Vec<&crate::OperationRecord> = self.operations.values().collect();
        ops.reverse();
        ops
    }

    /// Captures a [`crate::MerkleTreeSnapshot`] of the current working copy.
    ///
    /// # Errors
    /// Returns [`VcsError`] if scanning the working copy fails.
    pub fn snapshot(&self) -> Result<crate::MerkleTreeSnapshot, VcsError> {
        self.lock_working_copy().snapshot()
    }

    /// Commits the current working copy with `message` under external user / terminal attribution.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if snapshotting or persistence fails.
    pub fn commit_working_copy(&mut self, message: &str) -> Result<CommitId, VcsError> {
        let tree = self.lock_working_copy().snapshot()?;
        let parent_cid = self.current_commit_id.clone();
        let change_id = self.allocate_change_id();
        let attr = VcsAttribution::external_user();
        let new_cid = self.record_snapshot_commit_attributed(
            vec![parent_cid],
            change_id,
            tree,
            message,
            Some(attr),
        );
        let active_branch = self.active_branch_name();
        self.set_branch_head(&active_branch, &new_cid)?;
        self.save_state()?;
        Ok(new_cid)
    }

    /// Executes a `git`, `jj`, `ssh-keygen`, or `ssh-add` CLI invocation against this [`JjWorkspaceEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`BoxError`] on fatal VFS failure or invalid arguments.
    pub fn execute_git_or_jj(
        &mut self,
        applet: &str,
        args: &[String],
        env: &mut BoxEnv,
    ) -> Result<CommandOutput, BoxError> {
        use flm_box::{
            APPLET_GIT, APPLET_JJ, APPLET_SSH, SUBCMD_BLAME, SUBCMD_BRANCH, SUBCMD_CHECKOUT,
            SUBCMD_CLONE, SUBCMD_COMMIT, SUBCMD_DESCRIBE, SUBCMD_DIFF, SUBCMD_EDIT, SUBCMD_FETCH,
            SUBCMD_LOG, SUBCMD_MERGE, SUBCMD_NEW, SUBCMD_OP, SUBCMD_PULL, SUBCMD_PUSH,
            SUBCMD_REBASE, SUBCMD_REFLOG, SUBCMD_RESET, SUBCMD_RESTORE, SUBCMD_REVERT, SUBCMD_SHOW,
            SUBCMD_STATUS, SUBCMD_STATUS_SHORT, SUBCMD_SWITCH, SUBCMD_UNDO,
        };
        if flm_box::SshAppletKind::try_from_str(applet).is_some() {
            return self.execute_ssh_applet(applet, args);
        }
        let sub = args.first().map_or(SUBCMD_STATUS, String::as_str);
        let tail = args.get(1..).unwrap_or(&[]);
        match (applet, sub) {
            (APPLET_JJ, APPLET_SSH) => self.execute_ssh_applet(APPLET_JJ, tail),
            (_, SUBCMD_STATUS | SUBCMD_STATUS_SHORT) => self.cmd_status(tail),
            (_, SUBCMD_LOG) => Ok(self.cmd_log(tail)),
            (APPLET_GIT, SUBCMD_REFLOG) | (APPLET_JJ, SUBCMD_OP) => self.cmd_reflog_or_op(tail),
            (_, SUBCMD_DIFF | SUBCMD_SHOW) => self.cmd_diff(tail),
            (APPLET_GIT, SUBCMD_COMMIT) | (APPLET_JJ, SUBCMD_COMMIT | SUBCMD_DESCRIBE) => {
                self.cmd_commit(tail)
            }
            (APPLET_GIT | APPLET_JJ, SUBCMD_BRANCH) => self.cmd_branch(tail),
            (APPLET_GIT, SUBCMD_CHECKOUT | SUBCMD_SWITCH)
            | (APPLET_JJ, SUBCMD_EDIT | SUBCMD_NEW) => {
                self.cmd_checkout_or_switch(applet, sub, tail)
            }
            (APPLET_GIT | APPLET_JJ, SUBCMD_RESTORE) => self.cmd_restore(tail),
            (APPLET_GIT, SUBCMD_RESET) | (APPLET_JJ, SUBCMD_UNDO) => {
                self.cmd_reset_or_undo(applet, sub, tail)
            }
            (_, SUBCMD_REVERT) => self.cmd_revert(tail),
            (APPLET_GIT, SUBCMD_MERGE | SUBCMD_REBASE) => self.cmd_merge(tail),
            (_, SUBCMD_BLAME) => self.cmd_blame(tail),
            (APPLET_GIT, SUBCMD_CLONE) => self.cmd_clone(tail, env),
            (APPLET_GIT, SUBCMD_FETCH) => self.cmd_fetch(tail),
            (APPLET_GIT, SUBCMD_PULL) => self.cmd_pull(tail),
            (APPLET_GIT, SUBCMD_PUSH) => self.cmd_push(tail),
            (APPLET_JJ, APPLET_GIT) => match tail.first().map(String::as_str) {
                Some(SUBCMD_CLONE) => self.cmd_clone(tail.get(1..).unwrap_or(&[]), env),
                Some(SUBCMD_FETCH) => self.cmd_fetch(tail.get(1..).unwrap_or(&[])),
                Some(SUBCMD_PULL) => self.cmd_pull(tail.get(1..).unwrap_or(&[])),
                Some(SUBCMD_PUSH) => self.cmd_push(tail.get(1..).unwrap_or(&[])),
                _ => Ok(CommandOutput::success(format!(
                    "jj git: completed over JjWorkspaceEngine (head={})\n",
                    self.current_commit_id.as_str()
                ))),
            },
            _ => Ok(CommandOutput::success(format!(
                "{applet} {sub}: completed over JjWorkspaceEngine (head={})\n",
                self.current_commit_id.as_str()
            ))),
        }
    }

    fn cmd_status(&self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let short_mode = args.iter().any(|a| a == "-s" || a == "--short");
        let wc_snap = self
            .lock_working_copy()
            .snapshot()
            .map_err(vcs_to_box_err)?;
        let head_files = self
            .commits
            .get(&self.current_commit_id)
            .map(|c| &c.tree.files);

        let mut changes: Vec<(char, String)> = Vec::new();
        if let Some(head_map) = head_files {
            for (path, bytes) in &wc_snap.files {
                match head_map.get(path) {
                    None => changes.push(('A', path.clone())),
                    Some(old) if old != bytes => changes.push(('M', path.clone())),
                    Some(_) => {}
                }
            }
            for path in head_map.keys() {
                if !wc_snap.files.contains_key(path) {
                    changes.push(('D', path.clone()));
                }
            }
        }

        if short_mode {
            let mut out = String::new();
            for (code, path) in changes {
                let _fmt = writeln!(out, "{code}  {path}");
            }
            return Ok(CommandOutput::success(out));
        }

        let branch = self.active_branch_name();
        let mut out = format!(
            "On branch {branch}\nWorking copy (@) commit: {} (change: {}, op: {})\n",
            self.current_commit_id.as_str(),
            self.current_change_id.as_str(),
            self.current_op_id.as_str()
        );
        if changes.is_empty() {
            out.push_str("nothing to commit, working tree clean\n");
        } else {
            out.push_str("Changes in working copy:\n");
            for (code, path) in changes {
                let _fmt = writeln!(out, "  {code} {path}");
            }
        }
        Ok(CommandOutput::success(out))
    }

    fn cmd_commit(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let mut msg = "working copy commit".to_owned();
        let mut idx = 0usize;
        while let Some(arg) = args.get(idx) {
            if (arg == "-m" || arg == "-am" || arg == "--message")
                && let Some(m) = args.get(idx + 1)
            {
                msg.clone_from(m);
                break;
            }
            idx += 1;
        }
        let branch = self.active_branch_name();
        let new_cid = self.commit_working_copy(&msg).map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "[{branch} {}] {msg}\n",
            new_cid.as_str()
        )))
    }

    fn cmd_log(&self, args: &[String]) -> CommandOutput {
        let oneline = args.iter().any(|a| a == "--oneline");
        let mut limit = 20usize;
        let mut idx = 0usize;
        while let Some(arg) = args.get(idx) {
            if arg == "-n"
                && let Some(n_str) = args.get(idx + 1)
                && let Ok(n) = n_str.parse::<usize>()
            {
                limit = n;
                idx += 2;
                continue;
            }
            idx += 1;
        }

        let mut out = String::new();
        for node in self.recent_commits().into_iter().take(limit) {
            if oneline {
                let _fmt = writeln!(out, "{} {}", node.commit_id.as_str(), node.description);
            } else {
                let actor_label = node
                    .attribution
                    .as_ref()
                    .map_or_else(|| "user".to_owned(), VcsAttribution::git_author_name);
                let _fmt = writeln!(
                    out,
                    "commit {} (change: {})\nAuthor: {actor_label}\n\n    {}\n",
                    node.commit_id.as_str(),
                    node.change_id.as_str(),
                    node.description
                );
            }
        }
        CommandOutput::success(out)
    }

    fn cmd_reflog_or_op(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        if args.first().map(String::as_str) == Some("restore")
            && let Some(op_str) = args.get(1)
        {
            let cid = self
                .restore_operation(&OperationId(op_str.clone()))
                .map_err(vcs_to_box_err)?;
            return Ok(CommandOutput::success(format!(
                "Restored operation {op_str} -> working copy at {}\n",
                cid.as_str()
            )));
        }

        let mut out = String::new();
        for op in self.operations_history() {
            let _fmt = writeln!(
                out,
                "{} wc={} ({}): {}",
                op.op_id.as_str(),
                op.wc_commit_id.as_str(),
                op.wc_change_id.as_str(),
                op.description
            );
        }
        Ok(CommandOutput::success(out))
    }

    fn cmd_diff(&self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let rev_args: Vec<&String> = args
            .iter()
            .filter(|a| !a.starts_with('-') && *a != "--")
            .collect();

        if let (Some(rev_a), Some(rev_b)) = (rev_args.first(), rev_args.get(1))
            && let (Some(cid_a), Some(cid_b)) =
                (self.resolve_revision(rev_a), self.resolve_revision(rev_b))
            && let (Some(node_a), Some(node_b)) =
                (self.commits.get(&cid_a), self.commits.get(&cid_b))
        {
            return Ok(CommandOutput::success(render_tree_to_tree_diff(
                &node_a.tree.files,
                &node_b.tree.files,
            )));
        }

        let wc_snap = self
            .lock_working_copy()
            .snapshot()
            .map_err(vcs_to_box_err)?;
        if let Some(head_node) = self.commits.get(&self.current_commit_id) {
            let live_diff = render_tree_to_tree_diff(&head_node.tree.files, &wc_snap.files);
            if !live_diff.is_empty() {
                return Ok(CommandOutput::success(live_diff));
            }
        }

        let target_cid = rev_args
            .first()
            .and_then(|r| self.resolve_revision(r))
            .unwrap_or_else(|| self.current_commit_id.clone());
        let diff_summary = self
            .get_diff_for_commit(&target_cid)
            .map_err(vcs_to_box_err)?;
        let mut out = String::new();
        for f in diff_summary {
            out.push_str(&f.unified_diff);
            if !out.ends_with('\n') {
                out.push('\n');
            }
        }
        Ok(CommandOutput::success(out))
    }

    fn cmd_branch(&self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let clean: Vec<&String> = args
            .iter()
            .filter(|a| !a.starts_with('-') && *a != "list" && *a != "create")
            .collect();
        if let Some(new_branch) = clean.first() {
            self.set_branch_head(new_branch, &self.current_commit_id)
                .map_err(vcs_to_box_err)?;
            return Ok(CommandOutput::success(format!(
                "Created branch '{new_branch}' at {}\n",
                self.current_commit_id.as_str()
            )));
        }

        let active = self.active_branch_name();
        let mut names = BTreeSet::new();
        names.insert(DEFAULT_BRANCH_NAME.to_owned());
        names.insert(active.clone());
        match self.vfs.list_dir(&self.branch_dir_path()) {
            Ok(entries) => {
                for e in entries {
                    names.insert(e.name);
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Branch directory listing failed; using default/active branch set");
            }
        }
        let mut out = String::new();
        for name in names {
            let marker = if name == active { "*" } else { " " };
            let _fmt = writeln!(out, "{marker} {name}");
        }
        Ok(CommandOutput::success(out))
    }

    fn cmd_checkout_or_switch(
        &mut self,
        applet: &str,
        sub: &str,
        args: &[String],
    ) -> Result<CommandOutput, BoxError> {
        if let Some(dd_pos) = args.iter().position(|a| a == "--") {
            let paths: Vec<String> = args.get(dd_pos + 1..).unwrap_or(&[]).to_vec();
            return self.cmd_restore(&paths);
        }

        let create_new_branch = args.iter().any(|a| a == "-b" || a == "-c" || a == "-B");
        let target = args
            .iter()
            .find(|a| !a.starts_with('-'))
            .map_or(DEFAULT_BRANCH_NAME, String::as_str);

        if create_new_branch || (applet == "jj" && sub == "new") {
            let head_cid = self.current_commit_id.clone();
            let lineage = self
                .create_branch_from(&head_cid, &format!("branch {target}"))
                .map_err(vcs_to_box_err)?;
            self.set_branch_head(target, &lineage.jj_commit_id)
                .map_err(vcs_to_box_err)?;
            return Ok(CommandOutput::success(format!(
                "Switched to a new branch '{target}' ({})\n",
                lineage.jj_commit_id.as_str()
            )));
        }

        let target_cid =
            self.resolve_revision(target)
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: applet.to_owned(),
                    detail: format!("unknown revision or branch '{target}'"),
                })?;
        let _tree = self.checkout_commit(&target_cid).map_err(vcs_to_box_err)?;
        let branch_file = format!("{}/{target}", self.branch_dir_path());
        if self.vfs.exists(&branch_file) || target == DEFAULT_BRANCH_NAME {
            self.set_branch_head(target, &target_cid)
                .map_err(vcs_to_box_err)?;
        }
        Ok(CommandOutput::success(format!(
            "Switched working copy to '{target}' ({})\n",
            target_cid.as_str()
        )))
    }

    fn cmd_restore(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let paths: Vec<String> = args
            .iter()
            .filter(|a| !a.starts_with('-') && *a != "--")
            .cloned()
            .collect();
        if paths.is_empty() {
            return Err(BoxError::InvalidArgument {
                applet: "restore".to_owned(),
                detail: "missing file paths to restore".to_owned(),
            });
        }
        let head_cid = self.current_commit_id.clone();
        let _restored = self
            .restore_paths(&paths, &head_cid)
            .map_err(vcs_to_box_err)?;
        let _new_cid = self
            .commit_working_copy(&format!("Restore {} path(s)", paths.len()))
            .map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "Restored {} path(s) from {}\n",
            paths.len(),
            head_cid.as_str()
        )))
    }

    fn cmd_reset_or_undo(
        &mut self,
        applet: &str,
        sub: &str,
        args: &[String],
    ) -> Result<CommandOutput, BoxError> {
        if applet == "jj" && sub == "undo" {
            let parent_op = self
                .operations
                .get(&self.current_op_id)
                .and_then(|op| op.parent_op_id.clone());
            if let Some(pop) = parent_op {
                let cid = self.restore_operation(&pop).map_err(vcs_to_box_err)?;
                return Ok(CommandOutput::success(format!(
                    "Undid operation -> restored {} (commit {})\n",
                    pop.as_str(),
                    cid.as_str()
                )));
            }
        }

        let target_arg = args
            .iter()
            .find(|a| !a.starts_with('-'))
            .map_or("HEAD", String::as_str);
        if target_arg.starts_with("op-") {
            let cid = self
                .restore_operation(&OperationId(target_arg.to_owned()))
                .map_err(vcs_to_box_err)?;
            return Ok(CommandOutput::success(format!(
                "HEAD is now at {} (restored operation {target_arg})\n",
                cid.as_str()
            )));
        }

        let target_cid =
            self.resolve_revision(target_arg)
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: applet.to_owned(),
                    detail: format!("unknown reset revision '{target_arg}'"),
                })?;
        let _tree = self.checkout_commit(&target_cid).map_err(vcs_to_box_err)?;
        let active = self.active_branch_name();
        self.set_branch_head(&active, &target_cid)
            .map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "HEAD is now at {}\n",
            target_cid.as_str()
        )))
    }

    fn cmd_revert(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let target = args
            .iter()
            .find(|a| !a.starts_with('-'))
            .cloned()
            .unwrap_or_else(|| self.current_commit_id.0.clone());
        let target_cid =
            self.resolve_revision(&target)
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "revert".to_owned(),
                    detail: format!("unknown commit '{target}'"),
                })?;
        let _reverted_files = self
            .revert_commit(&target_cid, None)
            .map_err(vcs_to_box_err)?;
        let new_cid = self.current_commit_id.clone();
        let active = self.active_branch_name();
        self.set_branch_head(&active, &new_cid)
            .map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "[{} {}] Revert commit {}\n",
            active,
            new_cid.as_str(),
            target_cid.as_str()
        )))
    }

    fn cmd_merge(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let target =
            args.iter()
                .find(|a| !a.starts_with('-'))
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "merge".to_owned(),
                    detail: "missing branch or commit to merge".to_owned(),
                })?;
        let other_cid = self
            .resolve_revision(target)
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: "merge".to_owned(),
                detail: format!("unknown branch or commit '{target}'"),
            })?;
        let head_cid = self.current_commit_id.clone();
        let base_cid = self
            .find_common_ancestor(&head_cid, &other_cid)
            .unwrap_or_else(|| head_cid.clone());
        let (merge_cid, _outcome) = self
            .merge_subagent_commits(&base_cid, &[head_cid, other_cid.clone()])
            .map_err(vcs_to_box_err)?;
        let active = self.active_branch_name();
        self.set_branch_head(&active, &merge_cid)
            .map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "Merged '{target}' ({}) -> new merge commit {}\n",
            other_cid.as_str(),
            merge_cid.0.as_str()
        )))
    }

    pub(crate) fn find_common_ancestor(&self, a: &CommitId, b: &CommitId) -> Option<CommitId> {
        let mut ancestors_a = BTreeSet::new();
        let mut queue_a = std::collections::VecDeque::new();
        queue_a.push_back(a.clone());
        while let Some(cid) = queue_a.pop_front() {
            if ancestors_a.insert(cid.clone())
                && let Some(node) = self.commits.get(&cid)
            {
                for parent in &node.parents {
                    queue_a.push_back(parent.clone());
                }
            }
        }

        let mut visited_b = BTreeSet::new();
        let mut queue_b = std::collections::VecDeque::new();
        queue_b.push_back(b.clone());
        while let Some(cid) = queue_b.pop_front() {
            if ancestors_a.contains(&cid) {
                return Some(cid);
            }
            if visited_b.insert(cid.clone())
                && let Some(node) = self.commits.get(&cid)
            {
                for parent in &node.parents {
                    queue_b.push_back(parent.clone());
                }
            }
        }
        None
    }

    fn cmd_blame(&self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let path =
            args.iter()
                .find(|a| !a.starts_with('-'))
                .ok_or_else(|| BoxError::InvalidArgument {
                    applet: "blame".to_owned(),
                    detail: "missing file path for blame".to_owned(),
                })?;
        let blame = self.blame_file(path).map_err(vcs_to_box_err)?;
        let mut out = String::new();
        for line in blame {
            let actor = line.attribution.as_ref().map_or_else(
                || "External User".to_owned(),
                |attr| {
                    if attr.agent_id.is_empty() {
                        attr.git_author_name()
                    } else {
                        attr.agent_id.clone()
                    }
                },
            );
            let _fmt = writeln!(
                out,
                "{} ({} {:4}) {}",
                line.commit_id.as_str(),
                actor,
                line.line_number,
                line.line_content
            );
        }
        Ok(CommandOutput::success(out))
    }

    fn cmd_clone(&self, args: &[String], env: &BoxEnv) -> Result<CommandOutput, BoxError> {
        let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
        let url = positional
            .first()
            .ok_or_else(|| BoxError::InvalidArgument {
                applet: "clone".to_owned(),
                detail: "missing repository URL or source path".to_owned(),
            })?;
        let dest_name = positional.get(1).map_or_else(
            || {
                if crate::ssh::SshGitRemoteUrl::is_ssh_git_url(url)
                    && let Ok(parsed_ssh) = crate::ssh::SshGitRemoteUrl::parse(url)
                {
                    parsed_ssh.display_repo_name()
                } else {
                    url.trim_end_matches('/')
                        .trim_end_matches(".git")
                        .rsplit('/')
                        .next()
                        .unwrap_or("repo")
                        .to_owned()
                }
            },
            |s| (*s).clone(),
        );
        let dest_vfs_path = env.resolve_path(&dest_name)?;
        let summary = clone_repository_into_vfs_with_ssh_vault(
            url,
            &dest_vfs_path,
            None,
            self.vfs.clone(),
            Some(&self.ssh_key_vault()),
        )
        .map_err(vcs_to_box_err)?;
        let ssh_suffix = summary
            .authenticated_ssh_key_fingerprint
            .as_deref()
            .map_or_else(String::new, |fp| format!(", ssh-key: {fp}"));
        Ok(CommandOutput::success(format!(
            "Cloning into '{}'...\nInitialized colocated Jujutsu/Git workspace at {} (branch: {}, head: {}, {} files{})\n",
            dest_name,
            summary.destination_path,
            summary.branch,
            summary.head_commit_id,
            summary.file_count,
            ssh_suffix
        )))
    }

    fn cmd_fetch(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let active_branch = self.active_branch_name();
        let remote_override = args
            .iter()
            .find(|a| !a.starts_with('-') && *a != "main" && *a != &active_branch)
            .map(String::as_str);
        let files = self.git_fetch(remote_override).map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "Fetched {} file(s) from remote into origin/main\n",
            files.len()
        )))
    }

    fn cmd_pull(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let active_branch = self.active_branch_name();
        let remote_override = args
            .iter()
            .find(|a| !a.starts_with('-') && *a != "main" && *a != &active_branch)
            .map(String::as_str);
        let cid = self.git_pull(remote_override).map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(format!(
            "Fast-forwarded working copy to {}\n",
            cid.as_str()
        )))
    }

    fn cmd_push(&mut self, args: &[String]) -> Result<CommandOutput, BoxError> {
        let active_branch = self.active_branch_name();
        let remote_override = args
            .iter()
            .find(|a| !a.starts_with('-') && *a != "main" && *a != &active_branch)
            .map(String::as_str);
        let msg = self.git_push(remote_override).map_err(vcs_to_box_err)?;
        Ok(CommandOutput::success(msg))
    }
}

fn render_tree_to_tree_diff<V: AsRef<[u8]>>(
    before: &std::collections::BTreeMap<String, V>,
    after: &std::collections::BTreeMap<String, V>,
) -> String {
    let mut all_paths = BTreeSet::new();
    for k in before.keys().chain(after.keys()) {
        all_paths.insert(k.clone());
    }
    let mut out = String::new();
    for path in all_paths {
        let old_bytes = before.get(&path).map_or(&[][..], AsRef::as_ref);
        let new_bytes = after.get(&path).map_or(&[][..], AsRef::as_ref);
        if old_bytes == new_bytes {
            continue;
        }
        let old_str = String::from_utf8_lossy(old_bytes);
        let new_str = String::from_utf8_lossy(new_bytes);
        let diff =
            generate_unified_diff(&format!("a{path}"), &format!("b{path}"), &old_str, &new_str);
        out.push_str(&diff);
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

fn vcs_to_box_err(err: VcsError) -> BoxError {
    match err {
        VcsError::BoxVfsError(b) => b,
        other => BoxError::IoError {
            path: "/workspace".to_owned(),
            detail: other.to_string(),
        },
    }
}
