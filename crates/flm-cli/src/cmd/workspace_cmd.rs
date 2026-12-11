#![forbid(unsafe_code)]
//! `flm workspace pwd|cd|status|diff|revert|clone|ssh-keygen|ssh-import|ssh-list|ssh-mode` CLI surface
//! backed by `SharedWorkspaceContext` and `flm-vcs` (`JjWorkspaceEngine` + `SshKeyVault`) (`L73.G.2`).

use std::{path::PathBuf, sync::Arc};

use clap::{Args, Subcommand};
use flm_agent::SharedWorkspaceContext;
use flm_box::{BoxVfs, OsBoxVfs, ROOT_SLASH, normalize_vfs_path};
use flm_common::{Error, Result};
use flm_vcs::{
    DEFAULT_GITHUB_HOST, GitSshTransportMode, clone_repository_into_vfs_with_ssh_vault,
    workspace_ssh_vault,
};

/// CLI arguments for `flm workspace` (`L73.G.2`).
#[derive(Args, Debug, Clone, Default)]
pub struct WorkspaceCliArgs {
    /// Optional workspace root directory (defaults to current working directory).
    #[arg(long, global = true)]
    pub root: Option<PathBuf>,
    /// Workspace subcommand (`pwd`, `cd`, `status`, `diff`, `revert`, `clone`, `ssh-keygen`, `ssh-import`, `ssh-list`, `ssh-mode`; defaults to `status`).
    #[command(subcommand)]
    pub command: Option<WorkspaceSubcommand>,
}

/// Subcommands for `flm workspace` (`L73.G.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum WorkspaceSubcommand {
    /// Print the current workspace working directory (`SharedWorkspaceContext::pwd_display`).
    Pwd,
    /// Change the active workspace working directory (`SharedWorkspaceContext::chdir`).
    Cd {
        /// Target relative or absolute directory inside the workspace root.
        path: String,
    },
    /// Show workspace file status (`flm changes` / VCS status).
    Status,
    /// Show unified workspace diff (`flm diff`).
    Diff,
    /// Revert uncommitted workspace changes (`flm revert`).
    Revert,
    /// Clone a Git/Jujutsu repository (`git@host:owner/repo.git`, `ssh://...`, or `https://...`) into the workspace via `flm-vcs`.
    Clone {
        /// Source Git/SSH/HTTPS repository URL.
        url: String,
        /// Optional relative destination directory inside the workspace.
        #[arg(long)]
        dest: Option<String>,
        /// Optional branch name to check out (defaults to `main`).
        #[arg(long)]
        branch: Option<String>,
    },
    /// Generate a write-only `ssh-ed25519` keypair inside the workspace's `SshKeyVault`.
    SshKeygen {
        /// Human-readable label for the generated key.
        #[arg(long, default_value = "ferrisLM CLI Ed25519 Key")]
        label: String,
        /// Allowed SSH hostnames (`github.com`, `gitlab.com`, `*`).
        #[arg(long = "host", default_values_t = vec![DEFAULT_GITHUB_HOST.to_owned()])]
        allowed_hosts: Vec<String>,
    },
    /// Import an OpenSSH or PKCS#8 private key file into the write-only `SshKeyVault`.
    SshImport {
        /// Human-readable label for the imported key.
        #[arg(long)]
        label: String,
        /// Path to the private key PEM file on disk.
        #[arg(long)]
        pem_file: PathBuf,
        /// Optional OpenSSH public key line (`ssh-ed25519 AAAA...`).
        #[arg(long)]
        public_key: Option<String>,
        /// Allowed SSH hostnames (`github.com`, `gitlab.com`, `*`).
        #[arg(long = "host", default_values_t = vec![DEFAULT_GITHUB_HOST.to_owned()])]
        allowed_hosts: Vec<String>,
    },
    /// List public SSH key descriptors and active `GitSshTransportMode` in `SshKeyVault`.
    SshList,
    /// Get or set the canonical `GitSshTransportMode` (`auto_platform_default`, `in_process_pure_rust_ssh`, `system_ssh_broker`, `https_smart_git_fallback`).
    SshMode {
        /// Optional canonical transport mode wire name to set.
        mode: Option<String>,
    },
}

fn vcs_err_to_core(err: &impl std::fmt::Display) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        err.to_string(),
    ))
}

fn canonical_workspace_root_str(ctx: &SharedWorkspaceContext) -> String {
    let root = ctx.snapshot().root;
    normalize_vfs_path(ROOT_SLASH, &root.path.to_string_lossy())
        .unwrap_or_else(|_err| root.path.to_string_lossy().into_owned())
}

fn compute_git_diff_fallback(
    cwd: &std::path::Path,
    diff_blocks: &mut Vec<String>,
    changed_files: &mut Vec<String>,
) {
    let git_diff_out = match std::process::Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["diff", "HEAD"])
        .output()
    {
        Ok(out) if out.status.success() => Some(out.stdout),
        Ok(_) => match std::process::Command::new("git")
            .arg("-C")
            .arg(cwd)
            .arg("diff")
            .output()
        {
            Ok(out) if out.status.success() => Some(out.stdout),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(error = %err, "git diff fallback failed");
                None
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "git diff invocation failed");
            None
        }
    };
    if let Some(bytes) = git_diff_out {
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if !text.trim().is_empty() {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("+++ b/")
                    && !changed_files.iter().any(|p| p == rest)
                {
                    changed_files.push(rest.to_owned());
                }
            }
            diff_blocks.push(text);
        }
    }
    match std::process::Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["ls-files", "--others", "--exclude-standard"])
        .output()
    {
        Ok(untracked_out) if untracked_out.status.success() => {
            let untracked_text = String::from_utf8_lossy(&untracked_out.stdout);
            for rel in untracked_text
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let full_path = cwd.join(rel);
                match std::fs::read_to_string(&full_path) {
                    Ok(content) => {
                        if !changed_files.iter().any(|p| p == rel) {
                            changed_files.push(rel.to_owned());
                        }
                        let line_count = content.lines().count();
                        let mut block =
                            format!("--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1,{line_count} @@\n");
                        for l in content.lines() {
                            block.push('+');
                            block.push_str(l);
                            block.push('\n');
                        }
                        diff_blocks.push(block);
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, path = %full_path.display(), "Skipping unreadable untracked file in diff");
                    }
                }
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::debug!(error = %err, "git ls-files invocation failed");
        }
    }
}

fn compute_workspace_diff(cwd: &std::path::Path) -> (String, Vec<String>) {
    let mut diff_blocks = Vec::new();
    let mut changed_files = Vec::new();
    let mut jj_authoritative = false;

    if cwd.join(".jj").join("vcs_state.json").is_file() {
        let cwd_str = cwd.to_string_lossy().into_owned();
        match flm_vcs::JjWorkspaceEngine::new_native_colocated(&cwd_str, ROOT_SLASH) {
            Ok(engine) => {
                if let Some(commit) = engine.get_commit(engine.jj_commit_id()) {
                    match engine.lock_working_copy().snapshot() {
                        Ok(current_tree) => {
                            jj_authoritative = true;
                            for entry in flm_vcs::diff_merkle_trees(&commit.tree, &current_tree) {
                                changed_files.push(entry.path);
                                diff_blocks.push(entry.unified_diff);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed to snapshot working copy for workspace diff");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to open JjWorkspaceEngine for workspace diff");
            }
        }
    }

    if !jj_authoritative && diff_blocks.is_empty() {
        compute_git_diff_fallback(cwd, &mut diff_blocks, &mut changed_files);
    }

    (diff_blocks.join("\n"), changed_files)
}

fn revert_git_working_tree_fallback(cwd: &std::path::Path, reverted_files: &mut Vec<String>) {
    match std::process::Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["status", "--porcelain"])
        .output()
    {
        Ok(status_out) if status_out.status.success() => {
            let porcelain = String::from_utf8_lossy(&status_out.stdout);
            let mut git_dirty = Vec::new();
            for line in porcelain.lines() {
                if !line.starts_with("??")
                    && let Some(tail) = line.get(3..)
                {
                    let rel = tail.trim().to_owned();
                    if !rel.is_empty() {
                        git_dirty.push(rel);
                    }
                }
            }
            if !git_dirty.is_empty() {
                let checkout_res = std::process::Command::new("git")
                    .arg("-C")
                    .arg(cwd)
                    .args(["checkout", "--", "."])
                    .output();
                let restored = match checkout_res {
                    Ok(out) if out.status.success() => true,
                    Ok(_) => match std::process::Command::new("git")
                        .arg("-C")
                        .arg(cwd)
                        .args(["restore", "."])
                        .output()
                    {
                        Ok(out) => out.status.success(),
                        Err(err) => {
                            tracing::debug!(error = %err, "git restore fallback failed");
                            false
                        }
                    },
                    Err(err) => {
                        tracing::debug!(error = %err, "git checkout fallback failed");
                        false
                    }
                };
                if restored {
                    for f in git_dirty {
                        if !reverted_files.iter().any(|existing| existing == &f) {
                            reverted_files.push(f);
                        }
                    }
                }
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::debug!(error = %err, "git status invocation failed");
        }
    }
}

fn revert_workspace_changes(cwd: &std::path::Path) -> Result<Vec<String>> {
    let mut reverted_files = Vec::new();
    let mut jj_succeeded = false;

    if cwd.join(".jj").join("vcs_state.json").is_file() {
        let cwd_str = cwd.to_string_lossy().into_owned();
        match flm_vcs::JjWorkspaceEngine::new_native_colocated(&cwd_str, ROOT_SLASH) {
            Ok(engine) => {
                if let Some(commit) = engine.get_commit(engine.jj_commit_id()).cloned() {
                    match engine.lock_working_copy().snapshot() {
                        Ok(current_tree) => {
                            let diffs = flm_vcs::diff_merkle_trees(&commit.tree, &current_tree);
                            if !diffs.is_empty() {
                                engine
                                    .lock_working_copy()
                                    .materialize_tree(&commit.tree)
                                    .map_err(|e| vcs_err_to_core(&e))?;
                                for d in diffs {
                                    reverted_files.push(d.path);
                                }
                            }
                            jj_succeeded = true;
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed to snapshot working copy for workspace revert");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to open JjWorkspaceEngine for workspace revert");
            }
        }
    }

    if !jj_succeeded {
        revert_git_working_tree_fallback(cwd, &mut reverted_files);
    }

    Ok(reverted_files)
}

fn validate_clone_dest_relative_path(dest: &str) -> Result<&str> {
    let trimmed = dest.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.split(['/', '\\']).any(|seg| seg == "..")
        || std::path::Path::new(trimmed).components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "invalid clone destination `{dest}`: path traversal (`..`) or absolute path outside workspace is forbidden"
            ),
        )));
    }
    Ok(trimmed)
}

fn execute_workspace_clone_command(
    ctx: &SharedWorkspaceContext,
    url: &str,
    dest: Option<&str>,
    branch: Option<&str>,
    json_output: bool,
) -> Result<String> {
    let root_str = canonical_workspace_root_str(ctx);
    let repo_dir = match dest {
        Some(d) => validate_clone_dest_relative_path(d)?.to_owned(),
        None => {
            if flm_vcs::SshGitRemoteUrl::is_ssh_git_url(url)
                && let Ok(parsed) = flm_vcs::SshGitRemoteUrl::parse(url)
            {
                parsed.display_repo_name()
            } else {
                match url
                    .trim_end_matches('/')
                    .trim_end_matches(".git")
                    .rsplit('/')
                    .next()
                {
                    Some(name) if !name.is_empty() => name.to_owned(),
                    _ => "repo".to_owned(),
                }
            }
        }
    };
    validate_clone_dest_relative_path(&repo_dir)?;
    let dest_vfs_path = format!(
        "{}/{}",
        root_str.trim_end_matches('/'),
        repo_dir.trim_start_matches('/')
    );
    let vfs: Arc<dyn BoxVfs> = Arc::new(OsBoxVfs::with_virtual_root(&root_str, &root_str));
    let vault = workspace_ssh_vault(&root_str);
    let summary =
        clone_repository_into_vfs_with_ssh_vault(url, &dest_vfs_path, branch, vfs, Some(&vault))
            .map_err(|e| vcs_err_to_core(&e))?;
    if json_output {
        serde_json::to_string_pretty(&summary).map_err(Error::Json)
    } else {
        Ok(format!(
            "Cloned {} into {} (branch={}, head={}, files={})",
            summary.source_url,
            summary.destination_path,
            summary.branch,
            summary.head_commit_id,
            summary.file_count
        ))
    }
}

fn read_os_entropy_32() -> [u8; 32] {
    let mut buf = [0u8; 32];
    #[cfg(unix)]
    {
        match std::fs::File::open("/dev/urandom") {
            Ok(mut f) => match std::io::Read::read_exact(&mut f, &mut buf) {
                Ok(()) => return buf,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed reading /dev/urandom for SSH keygen entropy; falling back to UUID v4");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "Failed opening /dev/urandom for SSH keygen entropy; falling back to UUID v4");
            }
        }
    }
    let u1 = flm_runtime::tenant::TenantId::new_random()
        .uuid()
        .into_bytes();
    let u2 = flm_runtime::tenant::TenantId::new_random()
        .uuid()
        .into_bytes();
    buf[..16].copy_from_slice(&u1);
    buf[16..].copy_from_slice(&u2);
    buf
}

const STATUS_REVERTED: &str = "reverted";

#[derive(Debug, serde::Serialize)]
struct WorkspaceStatusReportJson<'a> {
    pwd: String,
    root: &'a std::path::Path,
    entries: &'a [String],
    changed_files: &'a [String],
}

#[derive(Debug, serde::Serialize)]
struct WorkspaceSshListReportJson<'a> {
    transport_mode: &'a str,
    keys: &'a [flm_vcs::SshKeyMetadata],
}

#[derive(Debug, serde::Serialize)]
struct WorkspaceSshModeReportJson<'a> {
    transport_mode: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct WorkspacePwdReportJson<'a, R> {
    pwd: &'a str,
    root: R,
}

#[derive(Debug, serde::Serialize)]
struct WorkspaceCdReportJson<'a> {
    pwd: &'a str,
    resolved: &'a std::path::Path,
}

#[derive(Debug, serde::Serialize)]
struct WorkspaceDiffReportJson<'a> {
    pwd: String,
    diff: &'a str,
    changed_files: &'a [String],
}

#[derive(Debug, serde::Serialize)]
struct WorkspaceRevertReportJson<'a> {
    pwd: String,
    status: &'static str,
    reverted_files: &'a [String],
}

fn execute_workspace_status_command(
    ctx: &SharedWorkspaceContext,
    json_output: bool,
) -> Result<String> {
    let cwd = ctx.effective_cwd();
    let (_diff_text, changed_files) = compute_workspace_diff(&cwd);
    let entries: Vec<String> = std::fs::read_dir(&cwd)
        .map_err(Error::Io)?
        .filter_map(|e| match e {
            Ok(d) => match d.file_name().into_string() {
                Ok(s) => Some(s),
                Err(os_str) => {
                    tracing::debug!(file_name = ?os_str, "Skipping non-UTF-8 workspace directory entry");
                    None
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "Skipping unreadable workspace directory entry");
                None
            }
        })
        .collect();
    if json_output {
        serde_json::to_string_pretty(&WorkspaceStatusReportJson {
            pwd: ctx.pwd_display(),
            root: &cwd,
            entries: &entries,
            changed_files: &changed_files,
        })
        .map_err(Error::Json)
    } else {
        Ok(format!(
            "Workspace {} ({} entries) — root: {}, changed: {}",
            ctx.pwd_display(),
            entries.len(),
            cwd.display(),
            changed_files.len()
        ))
    }
}

fn execute_workspace_ssh_command(
    ctx: &SharedWorkspaceContext,
    command: &WorkspaceSubcommand,
    json_output: bool,
) -> Result<String> {
    let root_str = canonical_workspace_root_str(ctx);
    let vault = workspace_ssh_vault(&root_str);
    match command {
        WorkspaceSubcommand::SshKeygen {
            label,
            allowed_hosts,
        } => {
            let entropy = read_os_entropy_32();
            let now_ms = match u64::try_from(flm_chat::types::current_timestamp_millis()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let meta = vault
                .generate_ed25519_keypair(label, allowed_hosts.clone(), &entropy, now_ms)
                .map_err(|e| vcs_err_to_core(&e))?;
            if json_output {
                serde_json::to_string_pretty(&meta).map_err(Error::Json)
            } else {
                Ok(format!(
                    "Generated {} ({}) -> {}",
                    meta.key_id, meta.fingerprint_sha256, meta.public_key_openssh
                ))
            }
        }
        WorkspaceSubcommand::SshImport {
            label,
            pem_file,
            public_key,
            allowed_hosts,
        } => {
            let pem = std::fs::read_to_string(pem_file).map_err(Error::Io)?;
            let now_ms = match u64::try_from(flm_chat::types::current_timestamp_millis()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let meta = vault
                .import_private_key(
                    label,
                    &pem,
                    public_key.as_deref(),
                    allowed_hosts.clone(),
                    now_ms,
                )
                .map_err(|e| vcs_err_to_core(&e))?;
            if json_output {
                serde_json::to_string_pretty(&meta).map_err(Error::Json)
            } else {
                Ok(format!(
                    "Imported {} ({}) for hosts [{}]",
                    meta.key_id,
                    meta.fingerprint_sha256,
                    meta.allowed_hosts.join(", ")
                ))
            }
        }
        WorkspaceSubcommand::SshList => {
            let keys = vault.list_keys();
            let mode = vault.transport_mode();
            if json_output {
                serde_json::to_string_pretty(&WorkspaceSshListReportJson {
                    transport_mode: mode.as_str(),
                    keys: &keys,
                })
                .map_err(Error::Json)
            } else {
                Ok(format!(
                    "Transport mode: {} ({} key(s) in SshKeyVault)",
                    mode.as_str(),
                    keys.len()
                ))
            }
        }
        WorkspaceSubcommand::SshMode { mode } => {
            if let Some(raw_mode) = mode {
                let parsed = raw_mode
                    .parse::<GitSshTransportMode>()
                    .map_err(|e| vcs_err_to_core(&e))?;
                vault.set_transport_mode(parsed);
            }
            let active = vault.transport_mode();
            if json_output {
                serde_json::to_string_pretty(&WorkspaceSshModeReportJson {
                    transport_mode: active.as_str(),
                })
                .map_err(Error::Json)
            } else {
                Ok(active.as_str().to_owned())
            }
        }
        _ => Err(Error::InvalidArgument(
            "non-SSH subcommand passed to execute_workspace_ssh_command".to_owned(),
        )),
    }
}

/// Executes `flm workspace` subcommands against a [`SharedWorkspaceContext`] and [`flm_vcs`] (`L73.G.2`).
///
/// # Errors
/// Returns an error if `chdir` escapes the workspace sandbox, transport mode is invalid, or VCS operations fail.
pub fn execute_workspace_command(
    ctx: &SharedWorkspaceContext,
    command: &WorkspaceSubcommand,
    json_output: bool,
) -> Result<String> {
    match command {
        WorkspaceSubcommand::Pwd => {
            let pwd = ctx.pwd_display();
            if json_output {
                serde_json::to_string_pretty(&WorkspacePwdReportJson {
                    pwd: &pwd,
                    root: ctx.snapshot().root,
                })
                .map_err(Error::Json)
            } else {
                Ok(pwd)
            }
        }
        WorkspaceSubcommand::Cd { path } => {
            let next = ctx.chdir(path).map_err(|e| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    e.to_string(),
                ))
            })?;
            let pwd = ctx.pwd_display();
            if json_output {
                serde_json::to_string_pretty(&WorkspaceCdReportJson {
                    pwd: &pwd,
                    resolved: &next,
                })
                .map_err(Error::Json)
            } else {
                Ok(pwd)
            }
        }
        WorkspaceSubcommand::Status => execute_workspace_status_command(ctx, json_output),
        WorkspaceSubcommand::Diff => {
            let cwd = ctx.effective_cwd();
            let (diff_text, changed_files) = compute_workspace_diff(&cwd);
            if json_output {
                serde_json::to_string_pretty(&WorkspaceDiffReportJson {
                    pwd: ctx.pwd_display(),
                    diff: &diff_text,
                    changed_files: &changed_files,
                })
                .map_err(Error::Json)
            } else if diff_text.trim().is_empty() {
                Ok(format!("Workspace diff clean for {}", ctx.pwd_display()))
            } else {
                Ok(diff_text)
            }
        }
        WorkspaceSubcommand::Revert => {
            let cwd = ctx.effective_cwd();
            let reverted_files = revert_workspace_changes(&cwd)?;
            if json_output {
                serde_json::to_string_pretty(&WorkspaceRevertReportJson {
                    pwd: ctx.pwd_display(),
                    status: STATUS_REVERTED,
                    reverted_files: &reverted_files,
                })
                .map_err(Error::Json)
            } else {
                Ok(format!(
                    "Reverted workspace {} ({} file(s): {:?})",
                    ctx.pwd_display(),
                    reverted_files.len(),
                    reverted_files
                ))
            }
        }
        WorkspaceSubcommand::Clone { url, dest, branch } => execute_workspace_clone_command(
            ctx,
            url,
            dest.as_deref(),
            branch.as_deref(),
            json_output,
        ),
        WorkspaceSubcommand::SshKeygen { .. }
        | WorkspaceSubcommand::SshImport { .. }
        | WorkspaceSubcommand::SshList
        | WorkspaceSubcommand::SshMode { .. } => {
            execute_workspace_ssh_command(ctx, command, json_output)
        }
    }
}

/// Entrypoint invoked by `flm workspace` (`L73.G.2`).
///
/// # Errors
/// Returns an error if the workspace root is invalid or the subcommand fails.
pub fn run_workspace_cmd(args: WorkspaceCliArgs, json_output: bool) -> Result<()> {
    let root = match args.root {
        Some(r) => r,
        None => std::env::current_dir().map_err(Error::Io)?,
    };
    let ws_ctx = flm_agent::WorkspaceContext::new(&root).map_err(|e| {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            e.to_string(),
        ))
    })?;
    let ctx = SharedWorkspaceContext::new(ws_ctx);
    let effective_cmd = args
        .command
        .as_ref()
        .unwrap_or(&WorkspaceSubcommand::Status);
    let out = execute_workspace_command(&ctx, effective_cmd, json_output)?;
    if json_output || !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{out}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssh_keygen_generates_distinct_keys_for_identical_labels_and_sets_timestamp() {
        let dir_a = tempfile::tempdir().expect("tempdir a");
        let dir_b = tempfile::tempdir().expect("tempdir b");
        let ctx_a = SharedWorkspaceContext::new(
            flm_agent::WorkspaceContext::new(dir_a.path()).expect("workspace a"),
        );
        let ctx_b = SharedWorkspaceContext::new(
            flm_agent::WorkspaceContext::new(dir_b.path()).expect("workspace b"),
        );
        let cmd = WorkspaceSubcommand::SshKeygen {
            label: "same-label".to_owned(),
            allowed_hosts: vec![DEFAULT_GITHUB_HOST.to_owned()],
        };
        let out_a = execute_workspace_command(&ctx_a, &cmd, true).expect("keygen a");
        let out_b = execute_workspace_command(&ctx_b, &cmd, true).expect("keygen b");
        let meta_a: flm_vcs::SshKeyMetadata = serde_json::from_str(&out_a).expect("parse meta a");
        let meta_b: flm_vcs::SshKeyMetadata = serde_json::from_str(&out_b).expect("parse meta b");
        assert_ne!(
            meta_a.public_key_openssh, meta_b.public_key_openssh,
            "ssh-keygen with identical labels must use OS entropy, not deterministic label bytes"
        );
        assert_ne!(meta_a.fingerprint_sha256, meta_b.fingerprint_sha256);
        assert!(
            meta_a.created_at_epoch_ms > 0 && meta_b.created_at_epoch_ms > 0,
            "created_at_epoch_ms must be populated with real Unix timestamp"
        );
    }

    #[test]
    fn workspace_clone_rejects_parent_dir_traversal_dest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = SharedWorkspaceContext::new(
            flm_agent::WorkspaceContext::new(dir.path()).expect("workspace"),
        );
        let err = execute_workspace_command(
            &ctx,
            &WorkspaceSubcommand::Clone {
                url: "https://example.com/org/repo.git".to_owned(),
                dest: Some("../escaped".to_owned()),
                branch: None,
            },
            false,
        )
        .expect_err(".. traversal in --dest must be rejected");
        assert!(err.to_string().contains("forbidden"));
    }
}
