#![forbid(unsafe_code)]
//! Write-Only SSH Key Vault & VCS Bridge FFI endpoints.
//!
//! Handles write-only Ed25519 keypair generation, OpenSSH PEM imports, SHA-256 digests,
//! and Single-Source-of-Truth JSON dispatching for clone/push operations via `JjWorkspaceEngine`.

use std::collections::BTreeMap;

use flm_vcs::{
    SshVaultCloneSuccessResponse, SshVaultCommitRecordDto, SshVaultDeleteKeyResponse,
    SshVaultErrorResponse, SshVaultKeyAddedResponse, SshVaultListKeysResponse, SshVaultOkResponse,
    SshVaultParseRemoteResponse, SshVaultPushSuccessResponse, SshVaultRecordCommitResponse,
    SshVaultResolveTransportResponse, SshVaultRpcEnvelope, SshVaultSchemaResponse,
    SshVaultSha256Response, SshVaultTransportModeResponse, to_ssh_rpc_json,
};

use crate::{names::ACTIVE_REPO_SUBPATH_FILE, state::get_app};

const DEFAULT_VIRTUAL_WORKSPACE_ROOT: &str = "/workspace";
const FALLBACK_STAGING_ROOT_NAME: &str = "flm_ssh_vault_workspaces";
const FALLBACK_DEFAULT_DIR: &str = "default";

#[flutter_rust_bridge::frb(ignore)]
pub(crate) fn resolve_workspace_root_str(workspace_root: &str) -> String {
    let trimmed = workspace_root.trim();
    if !trimmed.is_empty()
        && !trimmed.split(['/', '\\']).any(|seg| seg == "..")
        && !std::path::Path::new(trimmed)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return trimmed.to_owned();
    }
    match get_app() {
        Ok(app) => app.workdir().to_string_lossy().into_owned(),
        Err(err) => {
            tracing::debug!(error = %err, "get_app unavailable in SSH vault FFI; using /workspace");
            DEFAULT_VIRTUAL_WORKSPACE_ROOT.to_owned()
        }
    }
}

fn normalize_virtual_workspace_root(raw_root: &str) -> String {
    match flm_box::normalize_vfs_path("/", raw_root) {
        Ok(norm) => norm,
        Err(err) => {
            tracing::warn!(
                error = %err,
                raw_root,
                "Failed normalizing workspace_root; falling back to /workspace"
            );
            DEFAULT_VIRTUAL_WORKSPACE_ROOT.to_owned()
        }
    }
}

fn resolve_workspace_vault_key(workspace_root: &str) -> String {
    let raw_root = resolve_workspace_root_str(workspace_root);
    normalize_virtual_workspace_root(&raw_root)
}

fn fallback_temp_workspace_dir(virtual_root: &str) -> std::path::PathBuf {
    let sanitized = virtual_root
        .trim_start_matches('/')
        .replace(['/', '\\', ':'], "_");
    std::env::temp_dir()
        .join(FALLBACK_STAGING_ROOT_NAME)
        .join(if sanitized.is_empty() {
            FALLBACK_DEFAULT_DIR
        } else {
            &sanitized
        })
}

#[flutter_rust_bridge::frb(ignore)]
fn current_epoch_ms() -> u64 {
    flm_common::Clock::now_epoch_ms()
}

/// Lists all public SSH key descriptors (`Vec<flm_vcs::SshKeyMetadata>`) and the active
/// `GitSshTransportMode` in the workspace's write-only `SshKeyVault` as JSON.
///
/// # Errors
/// Returns an error string if JSON serialization fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn ssh_vault_list_keys_json(workspace_root: &str) -> Result<String, String> {
    let root = resolve_workspace_vault_key(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    serde_json::to_string(&SshVaultListKeysResponse {
        ok: true,
        transport_mode: Some(vault.transport_mode().as_str().to_owned()),
        keys: vault.list_keys(),
    })
    .map_err(|err| err.to_string())
}

fn format_key_added_json(meta: flm_vcs::SshKeyMetadata) -> Result<String, String> {
    serde_json::to_string(&SshVaultKeyAddedResponse::from_metadata(meta))
        .map_err(|err| err.to_string())
}

/// Generates a new write-only `ssh-ed25519` keypair via `ring` inside `flm_vcs::SshKeyVault`
/// and returns its public [`flm_vcs::SshKeyMetadata`] as JSON.
///
/// # Errors
/// Returns an error string if key generation fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn ssh_vault_generate_ed25519_json(
    workspace_root: &str,
    label: &str,
    allowed_hosts: Vec<String>,
    deterministic_seed_hex: Option<&str>,
) -> Result<String, String> {
    let root = resolve_workspace_vault_key(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let ts_ms = current_epoch_ms();
    let parsed_seed: Option<[u8; 32]> = match deterministic_seed_hex.map(str::trim) {
        None => None,
        Some(seed_hex) => {
            if seed_hex.len() != 64 {
                return Err(format!(
                    "Invalid deterministic_seed_hex: expected 64 hex chars (32 bytes), got {} chars",
                    seed_hex.len()
                ));
            }
            let decoded = hex::decode(seed_hex).map_err(|err| {
                format!("Invalid deterministic_seed_hex: hex decode failed: {err}")
            })?;
            let arr = <[u8; 32]>::try_from(decoded.as_slice()).map_err(|err| {
                format!("Invalid deterministic_seed_hex: expected 32 bytes: {err}")
            })?;
            Some(arr)
        }
    };
    let meta = if let Some(seed_arr) = parsed_seed {
        vault.generate_ed25519_keypair_from_exact_seed(label, allowed_hosts, &seed_arr, ts_ms)
    } else {
        vault.generate_ed25519_keypair(label, allowed_hosts, label.as_bytes(), ts_ms)
    }
    .map_err(|err| err.to_string())?;
    format_key_added_json(meta)
}

/// Imports a private key (`-----BEGIN OPENSSH PRIVATE KEY-----` or PKCS#8 PEM) into the
/// write-only `flm_vcs::SshKeyVault` and returns its public [`flm_vcs::SshKeyMetadata`] as JSON.
///
/// # Errors
/// Returns an error string if the PEM is malformed or label is empty.
#[flutter_rust_bridge::frb(ignore)]
pub fn ssh_vault_import_private_key_json(
    workspace_root: &str,
    label: &str,
    private_key_pem: &str,
    public_key_openssh: Option<&str>,
    allowed_hosts: Vec<String>,
) -> Result<String, String> {
    let root = resolve_workspace_vault_key(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let meta = vault
        .import_private_key(
            label,
            private_key_pem,
            public_key_openssh,
            allowed_hosts,
            current_epoch_ms(),
        )
        .map_err(|err| err.to_string())?;
    format_key_added_json(meta)
}

/// Zeroizes and removes a key from the workspace's `flm_vcs::SshKeyVault`.
///
/// # Errors
/// Returns an error string if the vault lock is poisoned.
#[flutter_rust_bridge::frb(ignore)]
pub fn ssh_vault_delete_key(workspace_root: &str, key_id: &str) -> Result<bool, String> {
    let root = resolve_workspace_vault_key(workspace_root);
    flm_vcs::workspace_ssh_vault(&root)
        .delete_key(key_id)
        .map_err(|err| err.to_string())
}

/// Sets the canonical [`flm_vcs::GitSshTransportMode`] on the workspace's `SshKeyVault`.
///
/// # Errors
/// Returns an error string if `mode_wire_name` is not one of the four canonical wire names.
#[flutter_rust_bridge::frb(ignore)]
pub fn ssh_vault_set_transport_mode(
    workspace_root: &str,
    mode_wire_name: &str,
) -> Result<String, String> {
    let parsed = mode_wire_name.parse::<flm_vcs::GitSshTransportMode>()?;
    let root = resolve_workspace_vault_key(workspace_root);
    flm_vcs::workspace_ssh_vault(&root).set_transport_mode(parsed);
    Ok(parsed.as_str().to_owned())
}

/// Computes the 64-character lowercase hexadecimal SHA-256 digest of `bytes` (FIPS 180-2 compliant).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn compute_sha256_hex(bytes: Vec<u8>) -> String {
    hex::encode(compute_sha256_bytes(bytes))
}

/// Computes the raw 32-byte SHA-256 digest of `bytes` (FIPS 180-2 compliant).
#[flutter_rust_bridge::frb(sync)]
#[must_use]
pub fn compute_sha256_bytes(bytes: Vec<u8>) -> Vec<u8> {
    use sha2::{Digest as _, Sha256};
    Sha256::digest(&bytes).to_vec()
}

fn copy_host_dir_into_vfs(
    src_dir: &std::path::Path,
    vfs_dest: &str,
    vfs: &dyn flm_box::BoxVfs,
) -> Result<(), String> {
    for entry_res in std::fs::read_dir(src_dir).map_err(|e| e.to_string())? {
        let entry = entry_res.map_err(|e| e.to_string())?;
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() {
            continue;
        }
        let name_str = entry.file_name().to_string_lossy().into_owned();
        if matches!(name_str.as_str(), ".git" | ".jj") {
            continue;
        }
        let path = entry.path();
        let child_vfs = format!("{vfs_dest}/{name_str}");
        if ft.is_dir() {
            copy_host_dir_into_vfs(&path, &child_vfs, vfs)?;
        } else if ft.is_file() {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            vfs.write_file(&child_vfs, &bytes)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn collect_materialized_vfs_files(
    vfs: &dyn flm_box::BoxVfs,
    dest_vfs_path: &str,
    repo_name: &str,
) -> BTreeMap<String, String> {
    let prefix = format!("{}/", dest_vfs_path.trim_end_matches('/'));
    vfs.snapshot_files()
        .map_or_else(
            |err| {
                tracing::debug!(error = %err, "snapshot_files failed in collect_materialized_vfs_files");
                BTreeMap::new().into_iter()
            },
            BTreeMap::into_iter,
        )
        .filter_map(|(path, bytes)| {
            path.strip_prefix(&prefix).map(|rel| {
                (
                    format!("{repo_name}/{rel}"),
                    String::from_utf8_lossy(&bytes).into_owned(),
                )
            })
        })
        .collect()
}

fn resolve_workspace_vfs_and_root(
    workspace_root: &str,
) -> (std::sync::Arc<dyn flm_box::BoxVfs>, String) {
    let trimmed = workspace_root.trim();
    let has_traversal = trimmed.split(['/', '\\']).any(|seg| seg == "..")
        || std::path::Path::new(trimmed)
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir));
    let raw_root = if has_traversal {
        tracing::warn!(
            workspace_root = trimmed,
            "Rejecting '..' traversal segment in workspace_root; falling back to default root"
        );
        resolve_workspace_root_str("")
    } else {
        resolve_workspace_root_str(workspace_root)
    };
    let virtual_root = normalize_virtual_workspace_root(&raw_root);
    let host_dir = match get_app() {
        Ok(app)
            if trimmed.is_empty()
                || has_traversal
                || virtual_root == DEFAULT_VIRTUAL_WORKSPACE_ROOT
                || virtual_root == "/workspace/default_ssh_vault" =>
        {
            app.workdir()
        }
        Ok(app) if virtual_root.starts_with("/workspace/") => app.workdir().join(
            virtual_root
                .trim_start_matches("/workspace/")
                .trim_start_matches('/'),
        ),
        _ if !virtual_root.starts_with(DEFAULT_VIRTUAL_WORKSPACE_ROOT)
            && std::path::Path::new(&raw_root).is_absolute() =>
        {
            match std::fs::create_dir_all(&raw_root) {
                Ok(()) => std::path::PathBuf::from(&raw_root),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        raw_root = %raw_root,
                        "Failed creating absolute workspace dir; falling back to temp staging dir"
                    );
                    fallback_temp_workspace_dir(&virtual_root)
                }
            }
        }
        _ => fallback_temp_workspace_dir(&virtual_root),
    };
    if let Err(err) = std::fs::create_dir_all(&host_dir) {
        tracing::debug!(error = %err, "Failed creating host workspace dir for SSH vault VFS");
    }
    let vfs: std::sync::Arc<dyn flm_box::BoxVfs> = std::sync::Arc::new(
        flm_box::OsBoxVfs::with_virtual_root(&host_dir.to_string_lossy(), &virtual_root),
    );
    (vfs, virtual_root)
}

fn resolve_active_engine_root(vfs: &dyn flm_box::BoxVfs, root: &str) -> String {
    let marker_path = format!("{}/{ACTIVE_REPO_SUBPATH_FILE}", root.trim_end_matches('/'));
    match vfs.read_to_string(&marker_path) {
        Ok(sub) => {
            let trimmed = sub.trim();
            if !trimmed.is_empty() && vfs.exists(trimmed) {
                return trimmed.to_owned();
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "no active_repo_subpath marker in resolve_active_engine_root");
        }
    }
    root.to_owned()
}

fn validate_inline_workspace_rel_path(raw_rel: &str, repo_prefix: &str) -> Result<String, String> {
    if raw_rel.is_empty() || raw_rel.contains('\0') || raw_rel.contains('\\') {
        return Err(format!("Invalid inline workspace file path '{raw_rel}'"));
    }
    for comp in std::path::Path::new(raw_rel).components() {
        match comp {
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(format!(
                    "Inline workspace file path '{raw_rel}' must be a relative path without '..' or root prefix"
                ));
            }
            std::path::Component::CurDir | std::path::Component::Normal(_) => {}
        }
    }
    let clean_rel = if !repo_prefix.is_empty()
        && let Some(stripped) = raw_rel.strip_prefix(&format!("{repo_prefix}/"))
    {
        stripped
    } else {
        raw_rel
    };
    if clean_rel.is_empty()
        || clean_rel == ".git"
        || clean_rel == ".jj"
        || clean_rel.starts_with(".git/")
        || clean_rel.starts_with(".jj/")
        || std::path::Path::new(clean_rel)
            .components()
            .any(|c| c.as_os_str() == ".git" || c.as_os_str() == ".jj")
    {
        return Err(format!(
            "Inline workspace file path '{raw_rel}' cannot target reserved VCS metadata (.git or .jj)"
        ));
    }
    Ok(clean_rel.to_owned())
}

fn apply_inline_workspace_files(
    files: Option<&BTreeMap<String, String>>,
    vfs: &dyn flm_box::BoxVfs,
    root: &str,
    engine_root: &str,
) -> Result<(), String> {
    let Some(files_map) = files else {
        return Ok(());
    };
    let clean_root = root.trim_end_matches('/');
    let clean_engine = engine_root.trim_end_matches('/');
    let repo_prefix = clean_engine
        .strip_prefix(clean_root)
        .unwrap_or("")
        .trim_start_matches('/');
    for (raw_rel, text) in files_map {
        let clean_rel = validate_inline_workspace_rel_path(raw_rel, repo_prefix)?;
        let target = format!("{clean_engine}/{clean_rel}");
        if let Some((parent, _)) = target.rsplit_once('/')
            && !parent.is_empty()
        {
            vfs.create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        vfs.write_file(&target, text.as_bytes())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn collect_engine_workspace_files(
    engine: &flm_vcs::JjWorkspaceEngine,
) -> Result<BTreeMap<String, Vec<u8>>, flm_vcs::VcsError> {
    let snap = engine.snapshot()?;
    let root_prefix = engine.workspace_root().trim_end_matches('/');
    let mut clean_files = BTreeMap::new();
    for (k, v) in snap.files {
        let rel = k
            .strip_prefix(root_prefix)
            .unwrap_or(&k)
            .trim_start_matches('/');
        if !rel.is_empty() && !rel.starts_with(".jj/") && !rel.starts_with(".git/") {
            clean_files.insert(rel.to_owned(), v.as_ref().to_vec());
        }
    }
    Ok(clean_files)
}

fn format_clone_summary_json(
    summary: &flm_vcs::ClonedWorkspaceSummary,
    vfs: &dyn flm_box::BoxVfs,
    repo_name: &str,
    scp_string: &str,
    mode_used: flm_config::GitSshTransportMode,
    status_message: &str,
    fallback_fp: Option<String>,
) -> String {
    let materialized = collect_materialized_vfs_files(vfs, &summary.destination_path, repo_name);
    let fp = summary
        .authenticated_ssh_key_fingerprint
        .clone()
        .or(fallback_fp);
    to_ssh_rpc_json(&SshVaultCloneSuccessResponse {
        ok: true,
        repo_name: repo_name.to_owned(),
        scp_string: scp_string.to_owned(),
        transport_mode: mode_used.as_str().to_owned(),
        status_message: status_message.to_owned(),
        materialized_files: materialized,
        authenticated_key_fingerprint: fp,
        commit_record: SshVaultCommitRecordDto {
            change_id: summary
                .head_operation_id
                .get(..8)
                .unwrap_or(&summary.head_operation_id)
                .to_owned(),
            commit_id: summary
                .head_commit_id
                .get(..8)
                .unwrap_or(&summary.head_commit_id)
                .to_owned(),
            author: flm_common::sys_mem::probe_default_commit_author(None),
            description: format!(
                "(working copy) Cloned \"{repo_name}\" via {}",
                mode_used.display_label()
            ),
            is_working_copy: true,
        },
    })
}

fn record_active_cloned_repo(vfs: &dyn flm_box::BoxVfs, root: &str, dest_vfs: &str) {
    let marker_path = format!("{}/{ACTIVE_REPO_SUBPATH_FILE}", root.trim_end_matches('/'));
    if let Some((parent, _)) = marker_path.rsplit_once('/')
        && let Err(err) = vfs.create_dir_all(parent)
    {
        tracing::debug!(error = %err, "create_dir_all for active_repo_subpath failed");
    }
    if let Err(err) = vfs.write_file(&marker_path, dest_vfs.as_bytes()) {
        tracing::debug!(error = %err, "write_file for active_repo_subpath failed");
    }
}

fn effective_vault_transport_mode(
    vault: &flm_vcs::SshKeyVault,
    req: &SshVaultRpcEnvelope,
) -> flm_config::GitSshTransportMode {
    let is_web = req.is_web == Some(true);
    let is_mobile = req.is_mobile == Some(true);
    let has_keys = !vault.list_keys().is_empty();
    vault
        .transport_mode()
        .resolve_for_platform_with_key(is_mobile, is_web, has_keys)
}

fn select_authorized_remote_key(
    vault: &flm_vcs::SshKeyVault,
    spec: &flm_vcs::SshOrHttpsGitRemoteSpec,
    effective_mode: flm_config::GitSshTransportMode,
) -> Result<
    (
        flm_config::GitSshTransportMode,
        Option<flm_vcs::SshKeyMetadata>,
    ),
    String,
> {
    let mode_used = if spec.is_https_remote {
        flm_config::GitSshTransportMode::HttpsSmartGitFallback
    } else {
        effective_mode
    };
    if !spec.is_https_remote && mode_used != flm_config::GitSshTransportMode::HttpsSmartGitFallback
    {
        let matched = vault.select_key_for_host(&spec.host);
        if matched.is_none() && mode_used != flm_config::GitSshTransportMode::SystemSshBroker {
            return Err(format!(
                "Permission denied (publickey): no SSH key in SshKeyVault is authorized for \"{}\". Import or generate an Ed25519 key above.",
                spec.host
            ));
        }
        return Ok((mode_used, matched));
    }
    Ok((mode_used, None))
}

fn dispatch_ssh_vault_clone(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let url = req.url.as_deref().unwrap_or("").trim();
    let (vfs, root) = resolve_workspace_vfs_and_root(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let effective_mode = effective_vault_transport_mode(&vault, req);

    if let Some(local_raw) = url.strip_prefix("file://").or_else(|| {
        (!url.contains("://") && !url.contains('@') && std::path::Path::new(url).is_dir())
            .then_some(url)
    }) {
        let local_path = std::path::Path::new(local_raw);
        let repo_name = local_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("repo")
            .trim_end_matches(".git");
        let src_vfs = format!("{}/__local_src__", root.trim_end_matches('/'));
        let dest_vfs = format!("{}/{repo_name}", root.trim_end_matches('/'));
        if let Err(err) = copy_host_dir_into_vfs(local_path, &src_vfs, vfs.as_ref()) {
            return to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
                effective_mode.as_str(),
                err,
            ));
        }
        let clone_res = flm_vcs::clone_repository_into_vfs_with_ssh_vault(
            &src_vfs,
            &dest_vfs,
            None,
            std::sync::Arc::clone(&vfs),
            Some(&vault),
        );
        if let Err(err) = vfs.remove_dir_all(&src_vfs) {
            tracing::debug!(error = %err, "Failed removing temporary __local_src__ VFS dir");
        }
        return match clone_res {
            Ok(summary) => {
                record_active_cloned_repo(vfs.as_ref(), &root, &dest_vfs);
                format_clone_summary_json(
                    &summary,
                    vfs.as_ref(),
                    repo_name,
                    url,
                    effective_mode,
                    &format!("Cloned local repository \"{repo_name}\" into workspace."),
                    None,
                )
            }
            Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
                effective_mode.as_str(),
                err.to_string(),
            )),
        };
    }

    let Ok(spec) = flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(url) else {
        return to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
            effective_mode.as_str(),
            "Invalid Git remote URL: expected git@host:owner/repo.git, ssh://git@host/owner/repo.git, or https://host/owner/repo.git.",
        ));
    };
    let (mode_used, matched_key) = match select_authorized_remote_key(&vault, &spec, effective_mode)
    {
        Ok(res) => res,
        Err(err) => {
            return to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
                effective_mode.as_str(),
                err,
            ));
        }
    };

    let repo_name = &spec.display_repo_name;
    let dest_vfs = format!("{}/{repo_name}", root.trim_end_matches('/'));
    match flm_vcs::clone_repository_into_vfs_with_ssh_vault(
        url,
        &dest_vfs,
        None,
        std::sync::Arc::clone(&vfs),
        Some(&vault),
    ) {
        Ok(summary) => {
            record_active_cloned_repo(vfs.as_ref(), &root, &dest_vfs);
            let auth_desc = match matched_key {
                Some(ref key) => format!("key \"{}\" ({})", key.label, key.fingerprint_sha256),
                None if mode_used == flm_config::GitSshTransportMode::HttpsSmartGitFallback => {
                    spec.canonical_https_uri.clone()
                }
                None => "Desktop SSH_AUTH_SOCK".to_owned(),
            };
            format_clone_summary_json(
                &summary,
                vfs.as_ref(),
                repo_name,
                &spec.scp_string,
                mode_used,
                &format!(
                    "Cloned \"{repo_name}\" into workspace via {} ({auth_desc}).",
                    mode_used.display_label()
                ),
                matched_key.map(|k| k.fingerprint_sha256),
            )
        }
        Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
            mode_used.as_str(),
            err.to_string(),
        )),
    }
}

fn dispatch_ssh_vault_push(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let url = req.url.as_deref().unwrap_or("").trim();
    let head_change_id = req.resolved_head_change_id();
    let head_commit_id = req.resolved_head_commit_id();
    let (vfs, root) = resolve_workspace_vfs_and_root(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let effective_mode = effective_vault_transport_mode(&vault, req);

    let Ok(spec) = flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(url) else {
        let msg = format!("Invalid push remote URL \"{url}\".");
        return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
            "",
            effective_mode.as_str(),
            &msg,
            &msg,
        ));
    };
    let (mode_used, matched_key) = match select_authorized_remote_key(&vault, &spec, effective_mode)
    {
        Ok(res) => res,
        Err(msg) => {
            return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
                spec.display_repo_name,
                effective_mode.as_str(),
                &msg,
                &msg,
            ));
        }
    };

    let engine_root = resolve_active_engine_root(vfs.as_ref(), &root);
    if let Err(err) =
        apply_inline_workspace_files(req.files.as_ref(), vfs.as_ref(), &root, &engine_root)
    {
        let status_msg = format!("Push to \"{}\" failed: {err}", spec.scp_string);
        return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
            spec.display_repo_name,
            mode_used.as_str(),
            err,
            status_msg,
        ));
    }

    let push_res =
        flm_vcs::JjWorkspaceEngine::new_box_vfs(std::sync::Arc::clone(&vfs), &engine_root)
            .and_then(|mut engine| {
                engine.set_ssh_key_vault(vault.clone());
                let clean_files = collect_engine_workspace_files(&engine)?;
                let commit_msg = format!("git push {head_change_id} ({head_commit_id})");
                if spec.is_https_remote
                    || mode_used == flm_config::GitSshTransportMode::HttpsSmartGitFallback
                {
                    flm_vcs::push_via_smart_http(
                        &spec.canonical_https_uri,
                        &clean_files,
                        &commit_msg,
                    )
                } else {
                    let parsed_ssh = flm_vcs::SshGitRemoteUrl::parse(url)?;
                    let (_sha, _pack) =
                        flm_vcs::build_packv2_from_files(&clean_files, &commit_msg)?;
                    if engine.remote_url().as_deref() == Some(url)
                        || vault.has_virtual_ssh_repository(url)
                    {
                        engine.git_push(Some(url))
                    } else {
                        flm_vcs::push_via_smart_http(
                            &parsed_ssh.to_smart_http_url(),
                            &clean_files,
                            &commit_msg,
                        )
                    }
                }
            });
    if let Err(err) = push_res {
        let status_msg = format!("Push to \"{}\" failed: {err}", spec.scp_string);
        return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
            spec.display_repo_name,
            mode_used.as_str(),
            err.to_string(),
            status_msg,
        ));
    }

    to_ssh_rpc_json(&SshVaultPushSuccessResponse {
        ok: true,
        repo_name: spec.display_repo_name,
        transport_mode: mode_used.as_str().to_owned(),
        status_message: format!(
            "Pushed {head_change_id} ({head_commit_id}) -> {} (main) via {}.",
            spec.scp_string,
            mode_used.display_label()
        ),
        authenticated_key_fingerprint: matched_key.map(|k| k.fingerprint_sha256),
    })
}

fn ok_or_err_json(res: Result<String, String>) -> String {
    res.unwrap_or_else(|err| to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)))
}

fn dispatch_ssh_vault_key_ops(req: &SshVaultRpcEnvelope, workspace_root: &str) -> Option<String> {
    match req.op.as_str() {
        "list" => Some(ok_or_err_json(ssh_vault_list_keys_json(workspace_root))),
        "generate_ed25519" => {
            let label = req.resolved_generate_label();
            Some(ok_or_err_json(ssh_vault_generate_ed25519_json(
                workspace_root,
                &label,
                req.resolved_allowed_hosts(),
                req.seed_hex.as_deref(),
            )))
        }
        "import_private_key" => Some(ok_or_err_json(ssh_vault_import_private_key_json(
            workspace_root,
            req.label.as_deref().unwrap_or(""),
            req.private_key_pem.as_deref().unwrap_or(""),
            req.public_key_openssh.as_deref(),
            req.resolved_allowed_hosts(),
        ))),
        "delete_key" => Some(
            match ssh_vault_delete_key(workspace_root, req.key_id.as_deref().unwrap_or("")) {
                Ok(deleted) => to_ssh_rpc_json(&SshVaultDeleteKeyResponse { ok: true, deleted }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)),
            },
        ),
        "set_transport_mode" => Some(
            match ssh_vault_set_transport_mode(workspace_root, req.mode.as_deref().unwrap_or("")) {
                Ok(wire) => to_ssh_rpc_json(&SshVaultTransportModeResponse {
                    ok: true,
                    transport_mode: wire,
                }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)),
            },
        ),
        "clear_vault" => {
            let root = resolve_workspace_vault_key(workspace_root);
            let vault = flm_vcs::workspace_ssh_vault(&root);
            for k in vault.list_keys() {
                if let Err(err) = vault.delete_key(&k.key_id) {
                    tracing::debug!(error = %err, "delete_key failed in clear_vault");
                }
            }
            vault.set_transport_mode(flm_vcs::GitSshTransportMode::AutoPlatformDefault);
            Some(to_ssh_rpc_json(&SshVaultOkResponse { ok: true }))
        }
        _ => None,
    }
}

fn dispatch_ssh_vault_record_commit(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let raw_msg = req.message.as_deref().unwrap_or("");
    let clean = if raw_msg.trim().is_empty() {
        "(no description set)"
    } else {
        raw_msg.trim()
    };
    let (vfs, root) = resolve_workspace_vfs_and_root(workspace_root);
    let engine_root = resolve_active_engine_root(vfs.as_ref(), &root);
    if let Err(err) =
        apply_inline_workspace_files(req.files.as_ref(), vfs.as_ref(), &root, &engine_root)
    {
        return to_ssh_rpc_json(&SshVaultErrorResponse::simple(err));
    }
    let mut engine =
        match flm_vcs::JjWorkspaceEngine::new_box_vfs(std::sync::Arc::clone(&vfs), &engine_root) {
            Ok(eng) => eng,
            Err(err) => return to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
        };
    let commit_id = match engine.commit_working_copy(clean) {
        Ok(cid) => cid,
        Err(err) => return to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
    };
    let change_id = engine.jj_change_id().as_str().to_owned();
    let commit_id_short = commit_id
        .as_str()
        .get(..8)
        .unwrap_or(commit_id.as_str())
        .to_owned();
    let author = req
        .author
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || {
                let ws_path = (!workspace_root.trim().is_empty())
                    .then(|| std::path::Path::new(workspace_root.trim()));
                flm_common::sys_mem::probe_default_commit_author(ws_path)
            },
            str::to_owned,
        );
    to_ssh_rpc_json(&SshVaultRecordCommitResponse {
        ok: true,
        commit_record: SshVaultCommitRecordDto {
            change_id,
            commit_id: commit_id_short,
            author,
            description: clean.to_owned(),
            is_working_copy: true,
        },
    })
}

/// Single-Source-of-Truth JSON dispatcher for `SshKeyVault`, `SshKeyAlgorithm::descriptors()`,
/// `GitSshTransportMode::descriptors()`, `SshGitRemoteUrl::parse_ssh_or_https`, and `JjWorkspaceEngine`
/// invoked by the Flutter/Dart FFI shell (`flm_ffi_ssh_vault_dispatch`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn ssh_vault_dispatch_json(request_json: &str) -> String {
    let req: SshVaultRpcEnvelope = match serde_json::from_str(request_json) {
        Ok(v) => v,
        Err(err) => {
            return to_ssh_rpc_json(&SshVaultErrorResponse::simple(format!(
                "Invalid SSH vault request JSON: {err}"
            )));
        }
    };
    let workspace_root = req.workspace_root.as_str();
    if let Some(res) = dispatch_ssh_vault_key_ops(&req, workspace_root) {
        return res;
    }
    match req.op.as_str() {
        "compute_sha256" => {
            let bytes = if let Some(ref hex_str) = req.hex_bytes {
                match hex::decode(hex_str) {
                    Ok(b) => b,
                    Err(err) => {
                        return to_ssh_rpc_json(&SshVaultErrorResponse::simple(format!(
                            "Invalid hex_bytes: {err}"
                        )));
                    }
                }
            } else if let Some(ref text) = req.text {
                text.as_bytes().to_vec()
            } else {
                Vec::new()
            };
            to_ssh_rpc_json(&SshVaultSha256Response {
                ok: true,
                hex: compute_sha256_hex(bytes),
            })
        }
        "schema" => to_ssh_rpc_json(&SshVaultSchemaResponse::canonical()),
        "parse_remote" => {
            match flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(req.url.as_deref().unwrap_or("")) {
                Ok(spec) => to_ssh_rpc_json(&SshVaultParseRemoteResponse { ok: true, spec }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
            }
        }
        "resolve_transport" => {
            let mode_str = req.resolved_mode_str();
            let is_web = req.is_web == Some(true);
            let is_mobile = req.is_mobile == Some(true);
            let has_key = req.has_in_app_private_key == Some(true);
            match mode_str.parse::<flm_config::GitSshTransportMode>() {
                Ok(mode) => to_ssh_rpc_json(&SshVaultResolveTransportResponse {
                    ok: true,
                    resolved_mode: mode
                        .resolve_for_platform_with_key(is_mobile, is_web, has_key)
                        .as_str()
                        .to_owned(),
                }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)),
            }
        }
        "clone" => dispatch_ssh_vault_clone(&req, workspace_root),
        "record_commit" => dispatch_ssh_vault_record_commit(&req, workspace_root),
        "push" => dispatch_ssh_vault_push(&req, workspace_root),
        other => to_ssh_rpc_json(&SshVaultErrorResponse::simple(format!(
            "Unknown ssh_vault_dispatch_json op: '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_sha256_hex_nist_vectors() {
        assert_eq!(
            compute_sha256_hex(Vec::new()),
            // FIXTURE-DIGEST: NIST test vector for empty bytes
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            compute_sha256_hex(b"abc".to_vec()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            compute_sha256_hex(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".to_vec()
            ),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(compute_sha256_bytes(b"abc".to_vec()).len(), 32);
    }

    #[test]
    fn test_record_commit_and_clone_push_via_real_jj_workspace_engine() {
        let temp = tempfile::tempdir().expect("tempdir");
        let ws_root = temp.path().to_string_lossy().into_owned();
        let gen_resp: SshVaultKeyAddedResponse = serde_json::from_str(&ssh_vault_dispatch_json(
            &serde_json::json!({"op": "generate_ed25519", "workspace_root": ws_root, "label": "Host Key", "allowed_hosts": ["github.com"]}).to_string(),
        )).expect("valid JSON");
        assert!(gen_resp.ok);

        let (_, norm_root) = resolve_workspace_vfs_and_root(&ws_root);
        let vault = flm_vcs::workspace_ssh_vault(&norm_root);
        let mut seeded = BTreeMap::new();
        seeded.insert("src/lib.rs".to_owned(), b"pub fn v1() {}\n".to_vec());
        vault
            .register_virtual_ssh_repository("git@github.com:ferrisLM-AI/native_repo.git", seeded)
            .expect("seed");

        let clone_resp: SshVaultCloneSuccessResponse = serde_json::from_str(&ssh_vault_dispatch_json(
            &serde_json::json!({"op": "clone", "workspace_root": ws_root, "url": "git@github.com:ferrisLM-AI/native_repo.git", "is_web": false, "is_mobile": true}).to_string(),
        )).expect("clone JSON");
        assert!(clone_resp.ok);
        assert!(temp.path().join("native_repo/src/lib.rs").is_file());

        let resp = ssh_vault_dispatch_json(
            &serde_json::json!({"op": "record_commit", "workspace_root": ws_root, "message": "feat: dynamic device author", "files": {"native_repo/src/lib.rs": "pub fn v2() {}\n"}}).to_string(),
        );
        let parsed: SshVaultRecordCommitResponse =
            serde_json::from_str(&resp).expect("commit JSON");
        assert!(parsed.ok);
        assert!(parsed.commit_record.change_id.starts_with("chg-"));
        let expected_host = flm_common::sys_mem::sanitize_hostname_for_email(
            &flm_common::sys_mem::probe_device_hostname(),
        );
        assert!(
            parsed
                .commit_record
                .author
                .ends_with(&format!("@{expected_host}"))
        );

        let push_resp: SshVaultPushSuccessResponse = serde_json::from_str(&ssh_vault_dispatch_json(
            &serde_json::json!({"op": "push", "workspace_root": ws_root, "url": "git@github.com:ferrisLM-AI/native_repo.git", "is_web": false, "is_mobile": true, "head_change_id": parsed.commit_record.change_id, "head_commit_id": parsed.commit_record.commit_id}).to_string(),
        )).expect("push JSON");
        assert!(push_resp.ok);
    }

    #[test]
    fn test_apply_inline_workspace_files_rejects_traversal_and_vcs_metadata_and_bad_seed_hex() {
        let vfs = flm_box::InMemoryBoxVfs::new("/workspace");
        for bad_path in [
            "../escape.txt",
            ".jj/active_repo_subpath",
            "repo/.git/config",
            "/etc/passwd",
        ] {
            let mut bad_files = BTreeMap::new();
            bad_files.insert(bad_path.to_owned(), "bad".to_owned());
            let err = apply_inline_workspace_files(
                Some(&bad_files),
                &vfs,
                "/workspace",
                "/workspace/repo",
            )
            .expect_err("forbidden inline workspace path must be rejected");
            assert_ne!(err, "");
        }

        let seed_err = ssh_vault_generate_ed25519_json(
            "/workspace",
            "bad-seed",
            vec!["github.com".to_owned()],
            Some("not-valid-hex"),
        )
        .expect_err("invalid deterministic_seed_hex must return Err");
        assert_ne!(seed_err, "");
    }
}
