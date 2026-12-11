//! Repository cloning operations (`jj git clone` / `git clone` / `vcs_clone`)
//! and remote file fetching for `flm-vcs`.

use std::sync::Arc;

use flm_box::{BoxVfs, normalize_vfs_path};
use serde::{Deserialize, Serialize};

use crate::{JjWorkspaceEngine, VcsError};

/// Default Git branch name checked out when none is specified.
pub const DEFAULT_BRANCH_NAME: &str = "main";

/// Maximum number of files allowed when materializing a remote clone or fetch.
pub const MAX_REMOTE_REPO_FILES: usize = jj_tree_sync::MAX_GIT_TREE_ENTRIES;

/// Maximum cumulative materialized byte size allowed for a remote clone or fetch (`256 MiB`).
pub const MAX_REMOTE_REPO_TOTAL_BYTES: usize = 256 * 1024 * 1024;

/// Maximum path nesting depth allowed for a remote repository relative path.
pub const MAX_REMOTE_PATH_DEPTH: usize = jj_tree_sync::MAX_GIT_TREE_DEPTH;

pub(crate) fn validate_remote_relative_path(rel: &str) -> Result<&str, VcsError> {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains('\\')
        || rel.contains('\0')
        || rel.bytes().any(|b| b == b'\r' || b == b'\n')
        || matches!(rel.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic())
    {
        return Err(VcsError::InvalidOperation {
            detail: format!("unsafe remote repository file path '{rel}'"),
        });
    }
    let mut component_count = 0usize;
    for raw_seg in rel.split('/') {
        component_count += 1;
        if component_count > MAX_REMOTE_PATH_DEPTH {
            return Err(VcsError::InvalidOperation {
                detail: format!(
                    "remote repository path '{rel}' exceeds max depth {MAX_REMOTE_PATH_DEPTH}"
                ),
            });
        }
        if raw_seg.is_empty() || raw_seg == "." || raw_seg == ".." {
            return Err(VcsError::InvalidOperation {
                detail: format!("path traversal component in remote repository path '{rel}'"),
            });
        }
        if jj_tree_sync::is_forbidden_vcs_path_segment(raw_seg) {
            return Err(VcsError::InvalidOperation {
                detail: format!("unsafe VCS metadata component in remote path '{rel}'"),
            });
        }
    }
    Ok(rel)
}

pub(crate) fn validate_remote_file_map(
    files: &std::collections::BTreeMap<String, Vec<u8>>,
) -> Result<(), VcsError> {
    if files.len() > MAX_REMOTE_REPO_FILES {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "remote repository file count {} exceeds max {MAX_REMOTE_REPO_FILES}",
                files.len()
            ),
        });
    }
    let mut cumulative_bytes = 0usize;
    for (rel, bytes) in files {
        let _valid = validate_remote_relative_path(rel)?;
        cumulative_bytes = cumulative_bytes
            .checked_add(bytes.len())
            .filter(|&sum| sum <= MAX_REMOTE_REPO_TOTAL_BYTES)
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: format!(
                    "remote repository unpacked size exceeds max {MAX_REMOTE_REPO_TOTAL_BYTES} bytes"
                ),
            })?;
    }
    Ok(())
}

/// Metadata describing a cloned repository workspace (`jj clone` / `git clone` / `vcs_clone`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClonedWorkspaceSummary {
    /// Source repository URL or path.
    pub source_url: String,
    /// Destination workspace path.
    pub destination_path: String,
    /// Checked-out branch name.
    pub branch: String,
    /// Head commit ID in the initialized [`JjWorkspaceEngine`].
    pub head_commit_id: String,
    /// Head operation ID in the initialized [`JjWorkspaceEngine`].
    pub head_operation_id: String,
    /// Number of materialized files in the cloned working copy.
    pub file_count: usize,
    /// Public SHA-256 fingerprint (`SHA256:...`) of the SSH key used by the out-of-sandbox broker, if cloned via SSH.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authenticated_ssh_key_fingerprint: Option<String>,
}

/// Fetches remote file tree from an SSH or HTTP/HTTPS remote Git repository URL.
///
/// # Errors
/// Returns [`VcsError`] if the remote is unreachable or cloning fails.
pub fn fetch_remote_files(
    source_url: &str,
    vfs: &Arc<dyn BoxVfs>,
    ssh_vault: Option<&crate::ssh::SshKeyVault>,
) -> Result<std::collections::BTreeMap<String, Vec<u8>>, VcsError> {
    if crate::ssh::SshGitRemoteUrl::is_ssh_git_url(source_url) {
        let parsed_ssh = crate::ssh::SshGitRemoteUrl::parse(source_url)?;
        let active_vault = match ssh_vault {
            Some(v) => v.clone(),
            None => crate::ssh::workspace_ssh_vault(vfs.root_path()),
        };
        let (_key_meta, ssh_files) = active_vault.broker_ssh_clone(&parsed_ssh)?;
        validate_remote_file_map(&ssh_files)?;
        return Ok(ssh_files);
    }
    if source_url.starts_with("http://")
        || source_url.starts_with("https://")
        || source_url.contains("github.com")
    {
        crate::git_smart_http::validate_http_url_syntax(source_url)?;
        match vfs.http_get(source_url) {
            Ok(payload) => {
                match crate::ssh_transport::unpack_git_packv2_to_files(&payload) {
                    Ok(pack_files) if !pack_files.is_empty() => {
                        validate_remote_file_map(&pack_files)?;
                        return Ok(pack_files);
                    }
                    Ok(_) => {}
                    Err(err) => tracing::trace!(error = %err, "payload is not PACKv2"),
                }
                match serde_json::from_slice::<std::collections::BTreeMap<String, String>>(&payload)
                {
                    Ok(file_map) if !file_map.is_empty() => {
                        let mapped: std::collections::BTreeMap<String, Vec<u8>> = file_map
                            .into_iter()
                            .map(|(k, v)| (k, v.into_bytes()))
                            .collect();
                        validate_remote_file_map(&mapped)?;
                        return Ok(mapped);
                    }
                    Ok(_) => {}
                    Err(err) => tracing::trace!(error = %err, "payload is not JSON file map"),
                }
                return Err(VcsError::InvalidOperation {
                    detail: format!(
                        "remote URL '{source_url}' returned non-Git HTTP payload ({} bytes)",
                        payload.len()
                    ),
                });
            }
            Err(err) => tracing::trace!(error = %err, "VFS http_get did not match mock"),
        }
        let fetched =
            crate::ssh_transport::negotiate_smart_http_clone(source_url, Some(vfs.as_ref()))?;
        validate_remote_file_map(&fetched)?;
        return Ok(fetched);
    }
    Err(VcsError::InvalidOperation {
        detail: format!("remote '{source_url}' is unreachable or not a valid Git repository"),
    })
}

/// Clones a repository from `source_url` into `dest_vfs_path` and initializes a [`JjWorkspaceEngine`].
///
/// Supports SSH Git remotes (`git@github.com:owner/repo.git` / `ssh://...`) via the workspace's
/// out-of-sandbox [`crate::ssh::SshKeyVault`], Git Smart-HTTP (`info/refs?service=git-upload-pack`
/// + `git-upload-pack`), GitHub/HTTPS JSON/pack manifests registered on `vfs.http_get`, or local VFS directories.
///
/// # Errors
///
/// Returns [`VcsError`] if SSH authentication fails, the remote is unreachable/invalid, or initializing the VCS store fails.
pub fn clone_repository_into_vfs(
    source_url: &str,
    dest_vfs_path: &str,
    branch: Option<&str>,
    vfs: Arc<dyn BoxVfs>,
) -> Result<ClonedWorkspaceSummary, VcsError> {
    let default_vault = crate::ssh::workspace_ssh_vault(vfs.root_path());
    clone_repository_into_vfs_with_ssh_vault(
        source_url,
        dest_vfs_path,
        branch,
        vfs,
        Some(&default_vault),
    )
}

/// Clones a repository from `source_url` into `dest_vfs_path` using an explicit [`crate::ssh::SshKeyVault`]
/// for SSH Git remote URLs (`git@github.com:owner/repo.git` or `ssh://...`).
///
/// # Errors
///
/// Returns [`VcsError`] if SSH authentication is denied, the remote is unreachable/invalid, or VFS initialization fails.
pub fn clone_repository_into_vfs_with_ssh_vault(
    source_url: &str,
    dest_vfs_path: &str,
    branch: Option<&str>,
    vfs: Arc<dyn BoxVfs>,
    ssh_vault: Option<&crate::ssh::SshKeyVault>,
) -> Result<ClonedWorkspaceSummary, VcsError> {
    let norm_dest = normalize_vfs_path(vfs.root_path(), dest_vfs_path)?;
    let branch_name = branch.unwrap_or(DEFAULT_BRANCH_NAME).to_owned();
    let mut materialized_count = 0usize;
    let mut authenticated_ssh_key_fingerprint: Option<String> = None;

    if crate::ssh::SshGitRemoteUrl::is_ssh_git_url(source_url) {
        let parsed_ssh = crate::ssh::SshGitRemoteUrl::parse(source_url)?;
        let active_vault = match ssh_vault {
            Some(v) => v.clone(),
            None => crate::ssh::workspace_ssh_vault(vfs.root_path()),
        };
        let (key_meta, ssh_files) = active_vault.broker_ssh_clone(&parsed_ssh)?;
        validate_remote_file_map(&ssh_files)?;
        authenticated_ssh_key_fingerprint = Some(key_meta.fingerprint_sha256);
        vfs.create_dir_all(&norm_dest)?;
        for (rel, bytes) in ssh_files {
            let valid_rel = validate_remote_relative_path(&rel)?;
            let file_path = format!("{norm_dest}/{}", valid_rel.trim_start_matches('/'));
            vfs.write_file(&file_path, &bytes)?;
            materialized_count += 1;
        }
        crate::ssh::set_workspace_ssh_vault(&norm_dest, active_vault);
    } else if source_url.starts_with("http://")
        || source_url.starts_with("https://")
        || source_url.contains("github.com")
    {
        let fetched = fetch_remote_files(source_url, &vfs, ssh_vault)?;
        vfs.create_dir_all(&norm_dest)?;
        for (rel, bytes) in fetched {
            let valid_rel = validate_remote_relative_path(&rel)?;
            let file_path = format!("{norm_dest}/{}", valid_rel.trim_start_matches('/'));
            vfs.write_file(&file_path, &bytes)?;
            materialized_count += 1;
        }
    } else if let Some(src_canon) = normalize_vfs_path(vfs.root_path(), source_url).map_or_else(
        |err| {
            tracing::debug!(error = %err, source_url, "Failed to normalize clone source VFS path");
            None
        },
        |p| vfs.exists(&p).then_some(p),
    ) {
        let all_files = vfs.snapshot_files()?;
        let prefix = format!("{}/", src_canon.trim_end_matches('/'));
        vfs.create_dir_all(&norm_dest)?;
        for (path, bytes) in all_files {
            if let Some(rel) = path.strip_prefix(&prefix)
                && !jj_tree_sync::contains_forbidden_vcs_segment(rel)
            {
                let valid_rel = validate_remote_relative_path(rel)?;
                let target = format!("{norm_dest}/{valid_rel}");
                vfs.write_file(&target, &bytes)?;
                materialized_count += 1;
            }
        }
    }

    if materialized_count == 0 {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "remote '{source_url}' is unreachable or did not yield any Git repository files"
            ),
        });
    }

    let mut engine = JjWorkspaceEngine::new_box_vfs(vfs, &norm_dest)?;
    engine.set_remote_url(source_url)?;
    let commit_msg = match authenticated_ssh_key_fingerprint.as_deref() {
        Some(fp) => format!("jj git clone {source_url} ({branch_name}) [ssh-key: {fp}]"),
        None => format!("jj git clone {source_url} ({branch_name})"),
    };
    let clone_cid = engine.commit_working_copy(&commit_msg)?;
    engine.set_branch_head(crate::git_remote_sync::REMOTE_TRACKING_BRANCH, &clone_cid)?;
    engine.set_branch_head(&branch_name, &clone_cid)?;

    Ok(ClonedWorkspaceSummary {
        source_url: source_url.to_owned(),
        destination_path: norm_dest,
        branch: branch_name,
        head_commit_id: clone_cid.as_str().to_owned(),
        head_operation_id: engine.current_operation_id().as_str().to_owned(),
        file_count: materialized_count,
        authenticated_ssh_key_fingerprint,
    })
}
