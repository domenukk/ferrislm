//! Remote URL persistence, `.git/config` remote resolution, and 3-way Smart-HTTP / SSH
//! synchronization for [`JjWorkspaceEngine`].

use std::collections::BTreeMap;

use crate::{CommitId, JjWorkspaceEngine, VcsAttribution, VcsError, git_clone::fetch_remote_files};

const DEFAULT_REMOTE_NAME: &str = "origin";
pub(crate) const REMOTE_TRACKING_BRANCH: &str = "origin/main";
const GIT_CONFIG_SUBPATH: &str = ".git/config";
const JJ_REMOTE_URL_SUBPATH: &str = ".jj/repo/store/remote_url";

#[derive(Debug, Default)]
struct ParsedGitConfigRemotes {
    remotes: BTreeMap<String, String>,
    branch_remotes: BTreeMap<String, String>,
}

impl ParsedGitConfigRemotes {
    fn parse(raw: &str) -> Self {
        let mut out = Self::default();
        let mut current_remote: Option<String> = None;
        let mut current_branch: Option<String> = None;

        for raw_line in raw.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
                continue;
            }
            if let Some(header) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                current_remote = parse_quoted_section_name(header, "remote");
                current_branch = parse_quoted_section_name(header, "branch");
                continue;
            }
            if let Some((key, val)) = trimmed.split_once('=') {
                let k = key.trim();
                let v = val.trim().trim_matches('"');
                if v.is_empty() {
                    continue;
                }
                if k.eq_ignore_ascii_case("url")
                    && let Some(ref rname) = current_remote
                {
                    let _prev = out.remotes.insert(rname.clone(), v.to_owned());
                } else if k.eq_ignore_ascii_case("remote")
                    && let Some(ref bname) = current_branch
                {
                    let _prev = out.branch_remotes.insert(bname.clone(), v.to_owned());
                }
            }
        }
        out
    }

    fn resolve_named(&self, name: &str) -> Option<String> {
        self.remotes.get(name).cloned()
    }

    fn resolve_for_branch(&self, active_branch: &str) -> Option<String> {
        if let Some(remote_name) = self.branch_remotes.get(active_branch)
            && let Some(url) = self.remotes.get(remote_name)
        {
            return Some(url.clone());
        }
        if let Some(origin_url) = self.remotes.get(DEFAULT_REMOTE_NAME) {
            return Some(origin_url.clone());
        }
        self.remotes.values().next().cloned()
    }
}

fn parse_quoted_section_name(header: &str, kind: &str) -> Option<String> {
    let rest = header.trim().strip_prefix(kind)?.trim();
    let unquoted = rest.strip_prefix('"')?.strip_suffix('"')?;
    (!unquoted.is_empty()).then(|| unquoted.to_owned())
}

fn is_direct_remote_url_or_path(spec: &str) -> bool {
    spec.contains("://")
        || crate::ssh::SshGitRemoteUrl::is_ssh_git_url(spec)
        || spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
}

fn merge_three_way_file_maps(
    base_files: &BTreeMap<String, crate::SharedFileBytes>,
    local_files: &BTreeMap<String, crate::SharedFileBytes>,
    remote_files: &BTreeMap<String, crate::SharedFileBytes>,
) -> BTreeMap<String, crate::SharedFileBytes> {
    if base_files.is_empty() {
        let mut combined = local_files.clone();
        for (path, bytes) in remote_files {
            let _prev = combined.insert(path.clone(), std::sync::Arc::clone(bytes));
        }
        return combined;
    }
    let (merged, _conflicts) =
        crate::merge::three_way_merge_file_maps(base_files, local_files, remote_files);
    merged
}

impl JjWorkspaceEngine {
    fn workspace_subpath(&self, subpath: &str) -> String {
        let root = self.workspace_root.trim_end_matches('/');
        if root.is_empty() {
            format!("/{subpath}")
        } else {
            format!("{root}/{subpath}")
        }
    }

    fn remote_url_file_path(&self) -> String {
        self.workspace_subpath(JJ_REMOTE_URL_SUBPATH)
    }

    fn git_config_file_path(&self) -> String {
        self.workspace_subpath(GIT_CONFIG_SUBPATH)
    }

    fn jj_stored_remote_url(&self) -> Option<String> {
        self.vfs
            .read_to_string(&self.remote_url_file_path())
            .map_or_else(
                |err| {
                    tracing::trace!(error = %err, "no .jj remote_url file present");
                    None
                },
                |s| (!s.trim().is_empty()).then(|| s.trim().to_owned()),
            )
    }

    fn read_git_config_remotes(&self) -> Option<ParsedGitConfigRemotes> {
        match self.vfs.read_to_string(&self.git_config_file_path()) {
            Ok(raw) => Some(ParsedGitConfigRemotes::parse(&raw)),
            Err(err) => {
                tracing::trace!(error = %err, "no colocated .git/config file present");
                None
            }
        }
    }

    fn resolve_remote_target(&self, remote_or_url: Option<&str>) -> Result<String, VcsError> {
        if let Some(spec) = remote_or_url.map(str::trim).filter(|s| !s.is_empty()) {
            if is_direct_remote_url_or_path(spec) {
                return Ok(spec.to_owned());
            }
            if let Some(cfg) = self.read_git_config_remotes()
                && let Some(url) = cfg.resolve_named(spec)
            {
                return Ok(url);
            }
            if spec == DEFAULT_REMOTE_NAME
                && let Some(jj_url) = self.jj_stored_remote_url()
            {
                return Ok(jj_url);
            }
            return Ok(spec.to_owned());
        }
        self.remote_url().ok_or_else(|| VcsError::InvalidOperation {
            detail: "no remote URL configured for git fetch".to_owned(),
        })
    }

    /// Persists the primary `origin` remote URL for this workspace.
    ///
    /// # Errors
    /// Returns [`VcsError`] if writing to the workspace VFS fails.
    pub fn set_remote_url(&self, remote_url: &str) -> Result<(), VcsError> {
        let path = self.remote_url_file_path();
        if let Some((parent, _)) = path.rsplit_once('/')
            && !parent.is_empty()
        {
            self.vfs.create_dir_all(parent)?;
        }
        self.vfs
            .write_file(&path, format!("{}\n", remote_url.trim()).as_bytes())?;
        Ok(())
    }

    /// Returns the configured remote URL for this workspace from `.jj/repo/store/remote_url`
    /// or colocated `.git/config` (`[branch "<active>"] remote` / `[remote "origin"]`).
    #[must_use]
    pub fn remote_url(&self) -> Option<String> {
        if let Some(jj_url) = self.jj_stored_remote_url() {
            return Some(jj_url);
        }
        let active_branch = self.active_branch_name();
        self.read_git_config_remotes()
            .and_then(|cfg| cfg.resolve_for_branch(&active_branch))
    }

    fn record_or_reuse_remote_commit(
        &mut self,
        prev_remote_cid: Option<CommitId>,
        remote_tree: crate::MerkleTreeSnapshot,
        url: &str,
    ) -> CommitId {
        if let Some(ref prev_cid) = prev_remote_cid
            && self
                .commits
                .get(prev_cid)
                .is_some_and(|node| node.tree.tree_digest == remote_tree.tree_digest)
        {
            return prev_cid.clone();
        }

        let remote_parents = if let Some(prev_cid) = prev_remote_cid {
            vec![prev_cid]
        } else {
            let root_cid = CommitId(crate::engine::ROOT_COMMIT_ID_HEX.to_owned());
            if self
                .commits
                .get(&root_cid)
                .is_some_and(|node| node.tree.tree_digest == remote_tree.tree_digest)
            {
                return root_cid;
            }
            if self.commits.contains_key(&root_cid) {
                vec![root_cid]
            } else {
                Vec::new()
            }
        };

        let change_id = self.allocate_change_id();
        self.record_snapshot_commit_attributed(
            remote_parents,
            change_id,
            remote_tree,
            &format!("git fetch {url}"),
            Some(VcsAttribution::external_user()),
        )
    }

    /// Fetches objects from `remote_url_override` (a URL or configured remote name) or the
    /// workspace's active remote via Smart-HTTP or `SSHv2`, recording `origin/main` along its
    /// own remote commit lineage without modifying the working copy or parenting on local `HEAD`.
    ///
    /// # Errors
    /// Returns [`VcsError`] if no remote URL is configured or fetching fails.
    pub fn git_fetch(
        &mut self,
        remote_url_override: Option<&str>,
    ) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
        let url = self.resolve_remote_target(remote_url_override)?;
        let fetched = fetch_remote_files(&url, &self.vfs, Some(&self.ssh_key_vault()))?;
        let root = self.workspace_root.trim_end_matches('/');
        let mut normalized_files: BTreeMap<String, crate::SharedFileBytes> = BTreeMap::new();
        let mut cumulative_bytes = 0usize;
        if fetched.len() > crate::git_clone::MAX_REMOTE_REPO_FILES {
            return Err(VcsError::InvalidOperation {
                detail: format!(
                    "remote fetch file count {} exceeds max {}",
                    fetched.len(),
                    crate::git_clone::MAX_REMOTE_REPO_FILES
                ),
            });
        }
        for (k, v) in &fetched {
            let valid_rel = crate::git_clone::validate_remote_relative_path(k)?;
            cumulative_bytes = cumulative_bytes
                .checked_add(v.len())
                .filter(|&sum| sum <= crate::git_clone::MAX_REMOTE_REPO_TOTAL_BYTES)
                .ok_or_else(|| VcsError::InvalidOperation {
                    detail: format!(
                        "remote fetch total size exceeds max {} bytes",
                        crate::git_clone::MAX_REMOTE_REPO_TOTAL_BYTES
                    ),
                })?;
            let clean_rel = valid_rel.trim_start_matches('/');
            let full_path = if root.is_empty() {
                format!("/{clean_rel}")
            } else {
                format!("{root}/{clean_rel}")
            };
            let _prev = normalized_files.insert(full_path, std::sync::Arc::from(v.as_slice()));
        }
        let tree_digest = agent_vcs_core::compute_tree_digest(&normalized_files);
        let remote_tree = crate::MerkleTreeSnapshot {
            tree_digest,
            files: normalized_files,
        };
        let prev_remote_cid = self.resolve_revision(REMOTE_TRACKING_BRANCH);
        let saved_head = self.current_commit_id.clone();
        let saved_change = self.current_change_id.clone();
        let saved_branch = self.active_branch_name();
        let remote_cid = self.record_or_reuse_remote_commit(prev_remote_cid, remote_tree, &url);
        self.set_branch_head(REMOTE_TRACKING_BRANCH, &remote_cid)?;
        self.current_commit_id = saved_head.clone();
        self.current_change_id = saved_change;
        self.set_branch_head(&saved_branch, &saved_head)?;
        self.save_state()?;
        Ok(fetched)
    }

    /// Fetches objects from the remote and fast-forwards or 3-way merges them into the working
    /// copy and active branch (including removing files deleted upstream).
    ///
    /// # Errors
    /// Returns [`VcsError`] if fetching or updating the working copy fails.
    pub fn git_pull(&mut self, remote_url_override: Option<&str>) -> Result<CommitId, VcsError> {
        let saved_head = self.current_commit_id.clone();
        let local_snap = self.lock_working_copy().snapshot()?;
        let _fetched = self.git_fetch(remote_url_override)?;

        let (remote_cid, remote_files, remote_digest) = self
            .resolve_revision(REMOTE_TRACKING_BRANCH)
            .and_then(|cid| {
                self.commits
                    .get(&cid)
                    .map(|c| (cid, c.tree.files.clone(), c.tree.tree_digest.clone()))
            })
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "git fetch did not record origin/main commit".to_owned(),
            })?;

        let merge_base_cid = self.find_common_ancestor(&saved_head, &remote_cid);
        let base_files = match merge_base_cid
            .as_ref()
            .and_then(|cid| self.commits.get(cid))
        {
            Some(commit_node) => commit_node.tree.files.clone(),
            None => BTreeMap::new(),
        };

        let merged_files = merge_three_way_file_maps(&base_files, &local_snap.files, &remote_files);

        for existing_path in local_snap.files.keys() {
            if !merged_files.contains_key(existing_path) && self.vfs.exists(existing_path) {
                self.vfs.remove_file(existing_path)?;
            }
        }
        for (target_path, bytes) in &merged_files {
            if local_snap.files.get(target_path) != Some(bytes) {
                if let Some((parent, _)) = target_path.rsplit_once('/')
                    && !parent.is_empty()
                {
                    self.vfs.create_dir_all(parent)?;
                }
                self.vfs.write_file(target_path, bytes)?;
            }
        }

        let active_branch = self.active_branch_name();
        if saved_head == remote_cid && local_snap.tree_digest == remote_digest {
            return Ok(saved_head);
        }
        if merge_base_cid.as_ref() == Some(&remote_cid) && merged_files == local_snap.files {
            return Ok(saved_head);
        }
        if merge_base_cid.as_ref() == Some(&saved_head) && local_snap.files == base_files {
            self.current_commit_id = remote_cid.clone();
            self.set_branch_head(&active_branch, &remote_cid)?;
            self.save_state()?;
            return Ok(remote_cid);
        }

        let post_snap = self.lock_working_copy().snapshot()?;
        let parents = if saved_head == remote_cid {
            vec![saved_head]
        } else {
            vec![saved_head, remote_cid]
        };
        let change_id = self.current_change_id.clone();
        let new_cid = self.record_snapshot_commit_attributed(
            parents,
            change_id,
            post_snap,
            "git pull",
            Some(VcsAttribution::external_user()),
        );
        self.set_branch_head(&active_branch, &new_cid)?;
        self.save_state()?;
        Ok(new_cid)
    }

    /// Pushes the current working-copy tree as a `PACKv2` bundle to `remote_url_override` (or `origin`).
    ///
    /// # Errors
    /// Returns [`VcsError`] if no remote URL is configured or the remote rejects the push.
    pub fn git_push(&mut self, remote_url_override: Option<&str>) -> Result<String, VcsError> {
        let url = self.resolve_remote_target(remote_url_override)?;
        let snap = self.snapshot()?;
        let root_prefix = self.workspace_root.trim_end_matches('/');
        let mut clean_files = BTreeMap::new();
        for (k, v) in snap.files {
            let rel = k
                .strip_prefix(root_prefix)
                .unwrap_or(&k)
                .trim_start_matches('/');
            if jj_tree_sync::contains_forbidden_vcs_segment(rel) {
                continue;
            }
            let valid_rel = crate::git_clone::validate_remote_relative_path(rel)?;
            let _prev = clean_files.insert(valid_rel.to_owned(), v.as_ref().to_vec());
        }
        if url.starts_with("http://") || url.starts_with("https://") {
            crate::ssh_transport::push_via_smart_http(&url, &clean_files, "git push")?;
        } else if crate::ssh::SshGitRemoteUrl::is_ssh_git_url(&url) {
            let parsed = crate::ssh::SshGitRemoteUrl::parse(&url)?;
            let vault = self.ssh_key_vault();
            if vault.has_virtual_ssh_repository(&url) {
                let (_sha, _pack) =
                    crate::ssh_transport::build_packv2_from_files(&clean_files, "git push")?;
                vault.register_virtual_ssh_repository(&url, clean_files)?;
            } else {
                let _key_meta = vault.broker_ssh_push(&parsed, &clean_files, "git push")?;
            }
        } else {
            return Err(VcsError::InvalidOperation {
                detail: format!("unsupported git push remote URL: '{url}'"),
            });
        }
        let active_branch = self.active_branch_name();
        let head_cid = self.current_commit_id.clone();
        self.set_branch_head(REMOTE_TRACKING_BRANCH, &head_cid)?;
        self.set_branch_head(&active_branch, &head_cid)?;
        self.save_state()?;
        Ok(format!(
            "To {url}\n   {} -> main\n",
            self.current_commit_id.as_str()
        ))
    }
}
