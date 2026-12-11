//! Web WASM SSH Key Vault and Jujutsu/Git VCS JSON RPC dispatcher (`flm_ssh_vault_dispatch_json`).
//!
//! Mirrors the native `flm_ffi_ssh_vault_dispatch` JSON contract using strongly-typed [`flm_vcs`]
//! RPC envelopes and response structs so browser sessions share the exact same Rust `SshKeyVault`,
//! `SshGitRemoteUrl`, and commit/clone logic without untyped JSON manipulation.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock},
};

use flm_vcs::{
    SshVaultCloneSuccessResponse, SshVaultCommitRecordDto, SshVaultDeleteKeyResponse,
    SshVaultErrorResponse, SshVaultKeyAddedResponse, SshVaultListKeysResponse, SshVaultOkResponse,
    SshVaultParseRemoteResponse, SshVaultPushSuccessResponse, SshVaultRecordCommitResponse,
    SshVaultResolveTransportResponse, SshVaultRpcEnvelope, SshVaultSchemaResponse,
    SshVaultSha256Response, SshVaultTransportModeResponse, to_ssh_rpc_json,
};

const DEFAULT_WORKSPACE_ROOT: &str = "/workspace/web_default";
const ACTIVE_REPO_SUBPATH_FILE: &str = ".jj/active_repo_subpath";

fn web_workspace_vfs_registry() -> &'static Mutex<BTreeMap<String, Arc<dyn flm_box::BoxVfs>>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<String, Arc<dyn flm_box::BoxVfs>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn workspace_vfs_for_root(root: &str) -> Arc<dyn flm_box::BoxVfs> {
    let key = root.trim_end_matches('/').to_owned();
    let mut guard = web_workspace_vfs_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        guard
            .entry(key.clone())
            .or_insert_with(|| Arc::new(flm_box::InMemoryBoxVfs::new(&key))),
    )
}

fn resolve_active_engine_root(vfs: &dyn flm_box::BoxVfs, root: &str) -> String {
    let clean_root = root.trim_end_matches('/');
    let marker_path = format!("{clean_root}/{ACTIVE_REPO_SUBPATH_FILE}");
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
    let clean_engine_root = engine_root.trim_end_matches('/');
    let repo_prefix = clean_engine_root
        .strip_prefix(clean_root)
        .unwrap_or("")
        .trim_start_matches('/');
    for (raw_rel, text) in files_map {
        let clean_rel = raw_rel.trim_start_matches('/');
        let target_path = if !repo_prefix.is_empty()
            && let Some(stripped) = clean_rel.strip_prefix(&format!("{repo_prefix}/"))
        {
            format!("{clean_engine_root}/{stripped}")
        } else {
            format!("{clean_engine_root}/{clean_rel}")
        };
        if let Some((parent, _)) = target_path.rsplit_once('/')
            && !parent.is_empty()
        {
            vfs.create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        vfs.write_file(&target_path, text.as_bytes())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn resolve_workspace_root_str(workspace_root: &str) -> String {
    let trimmed = workspace_root.trim();
    if trimmed.is_empty() {
        DEFAULT_WORKSPACE_ROOT.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn decode_hex_payload(hex_str: &str) -> Result<Vec<u8>, String> {
    if !hex_str.len().is_multiple_of(2) {
        return Err(format!("odd hex length: {}", hex_str.len()));
    }
    let mut out = Vec::with_capacity(hex_str.len() >> 1);
    for chunk in hex_str.as_bytes().as_chunks::<2>().0 {
        let pair = std::str::from_utf8(chunk).map_err(|err| format!("invalid hex utf-8: {err}"))?;
        let val = u8::from_str_radix(pair, 16)
            .map_err(|err| format!("invalid hex byte '{pair}': {err}"))?;
        out.push(val);
    }
    Ok(out)
}

fn ssh_vault_resolve_transport_json(req: &SshVaultRpcEnvelope) -> String {
    let mode_str = req.resolved_mode_str();
    let is_web = req.is_web != Some(false);
    let is_mobile = req.is_mobile == Some(true);
    let has_key = req.has_in_app_private_key == Some(true);
    match mode_str.parse::<flm_config::GitSshTransportMode>() {
        Ok(mode) => {
            let resolved = mode.resolve_for_platform_with_key(is_mobile, is_web, has_key);
            to_ssh_rpc_json(&SshVaultResolveTransportResponse {
                ok: true,
                resolved_mode: resolved.as_str().to_owned(),
            })
        }
        Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)),
    }
}

fn dispatch_generate_ed25519(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let label = req.resolved_generate_label();
    let allowed_hosts = req.resolved_allowed_hosts();
    let root = resolve_workspace_root_str(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let ts_ms = u64::try_from(vault.list_keys().len()).map_or(1, |n| n + 1);
    let parsed_seed: Option<[u8; 32]> = req
        .seed_hex
        .as_deref()
        .map(str::trim)
        .and_then(|s| s.get(..64))
        .and_then(|s| match hex::decode(s) {
            Ok(v) => match <[u8; 32]>::try_from(v.as_slice()) {
                Ok(arr) => Some(arr),
                Err(err) => {
                    tracing::debug!("failed to convert decoded hex to 32-byte array: {err}");
                    None
                }
            },
            Err(err) => {
                tracing::debug!("failed to decode deterministic seed hex: {err}");
                None
            }
        });
    let res = if let Some(seed_arr) = parsed_seed {
        vault.generate_ed25519_keypair_from_exact_seed(&label, allowed_hosts, &seed_arr, ts_ms)
    } else {
        vault.generate_ed25519_keypair(&label, allowed_hosts, label.as_bytes(), ts_ms)
    };
    match res {
        Ok(meta) => to_ssh_rpc_json(&SshVaultKeyAddedResponse::from_metadata(meta)),
        Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
    }
}

fn dispatch_import_private_key(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let label = req.label.as_deref().unwrap_or("");
    let private_key_pem = req.private_key_pem.as_deref().unwrap_or("");
    let public_key_openssh = req.public_key_openssh.as_deref();
    let allowed_hosts = req.resolved_allowed_hosts();
    let root = resolve_workspace_root_str(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let ts_ms = u64::try_from(vault.list_keys().len()).map_or(1, |n| n + 1);
    match vault.import_private_key(
        label,
        private_key_pem,
        public_key_openssh,
        allowed_hosts,
        ts_ms,
    ) {
        Ok(meta) => to_ssh_rpc_json(&SshVaultKeyAddedResponse::from_metadata(meta)),
        Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
    }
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

fn dispatch_clone(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let url = req.url.as_deref().unwrap_or("").trim();
    let is_web = req.is_web != Some(false);
    let is_mobile = req.is_mobile == Some(true);
    let root = resolve_workspace_root_str(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let has_keys = !vault.list_keys().is_empty();
    let effective_mode = vault
        .transport_mode()
        .resolve_for_platform_with_key(is_mobile, is_web, has_keys);

    let Ok(spec) = flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(url) else {
        return to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
            effective_mode.as_str(),
            "Invalid Git remote URL: expected git@host:owner/repo.git, ssh://git@host/owner/repo.git, or https://host/owner/repo.git.",
        ));
    };

    let mode_used = if spec.is_https_remote {
        flm_config::GitSshTransportMode::HttpsSmartGitFallback
    } else {
        effective_mode
    };

    let mut matched_key: Option<flm_vcs::SshKeyMetadata> = None;
    if !spec.is_https_remote && mode_used != flm_config::GitSshTransportMode::HttpsSmartGitFallback
    {
        matched_key = vault.select_key_for_host(&spec.host);
        if matched_key.is_none() && mode_used != flm_config::GitSshTransportMode::SystemSshBroker {
            return to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
                mode_used.as_str(),
                format!(
                    "Permission denied (publickey): no SSH key in SshKeyVault is authorized for \"{}\". Import or generate an Ed25519 key above.",
                    spec.host
                ),
            ));
        }
    }

    let repo_name = &spec.display_repo_name;
    let dest_vfs = format!("{}/{repo_name}", root.trim_end_matches('/'));
    let vfs = workspace_vfs_for_root(&root);
    match flm_vcs::clone_repository_into_vfs_with_ssh_vault(
        url,
        &dest_vfs,
        None,
        Arc::clone(&vfs),
        Some(&vault),
    ) {
        Ok(summary) => {
            let marker_path = format!("{}/{ACTIVE_REPO_SUBPATH_FILE}", root.trim_end_matches('/'));
            if let Some((parent, _)) = marker_path.rsplit_once('/')
                && let Err(err) = vfs.create_dir_all(parent)
            {
                tracing::debug!(error = %err, "create_dir_all for active_repo_subpath failed");
            }
            if let Err(err) = vfs.write_file(&marker_path, dest_vfs.as_bytes()) {
                tracing::debug!(error = %err, "write_file for active_repo_subpath failed");
            }
            let auth_desc = match matched_key {
                Some(ref key) => format!("key \"{}\" ({})", key.label, key.fingerprint_sha256),
                None if mode_used == flm_config::GitSshTransportMode::HttpsSmartGitFallback => {
                    spec.canonical_https_uri.clone()
                }
                None => "Desktop SSH_AUTH_SOCK".to_owned(),
            };
            let materialized = collect_materialized_vfs_files(vfs.as_ref(), &dest_vfs, repo_name);
            let fp = summary
                .authenticated_ssh_key_fingerprint
                .or_else(|| matched_key.map(|k| k.fingerprint_sha256));
            to_ssh_rpc_json(&SshVaultCloneSuccessResponse {
                ok: true,
                repo_name: repo_name.clone(),
                scp_string: spec.scp_string,
                transport_mode: mode_used.as_str().to_owned(),
                status_message: format!(
                    "Cloned \"{repo_name}\" into workspace via {} ({auth_desc}).",
                    mode_used.display_label()
                ),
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
        Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::with_transport(
            mode_used.as_str(),
            err.to_string(),
        )),
    }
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

fn dispatch_push(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let url = req.url.as_deref().unwrap_or("").trim();
    let is_web = req.is_web != Some(false);
    let is_mobile = req.is_mobile == Some(true);
    let head_change_id = req.resolved_head_change_id();
    let head_commit_id = req.resolved_head_commit_id();
    let root = resolve_workspace_root_str(workspace_root);
    let vault = flm_vcs::workspace_ssh_vault(&root);
    let has_keys = !vault.list_keys().is_empty();
    let effective_mode = vault
        .transport_mode()
        .resolve_for_platform_with_key(is_mobile, is_web, has_keys);

    let Ok(spec) = flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(url) else {
        let msg = format!("Invalid push remote URL \"{url}\".");
        return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
            "",
            effective_mode.as_str(),
            &msg,
            &msg,
        ));
    };
    let mode_used = if spec.is_https_remote {
        flm_config::GitSshTransportMode::HttpsSmartGitFallback
    } else {
        effective_mode
    };
    let mut matched_key: Option<flm_vcs::SshKeyMetadata> = None;
    if !spec.is_https_remote && mode_used != flm_config::GitSshTransportMode::HttpsSmartGitFallback
    {
        matched_key = vault.select_key_for_host(&spec.host);
        if matched_key.is_none() && mode_used != flm_config::GitSshTransportMode::SystemSshBroker {
            let msg = format!(
                "Permission denied (publickey): no SSH key in SshKeyVault is authorized for \"{}\".",
                spec.host
            );
            return to_ssh_rpc_json(&SshVaultErrorResponse::push_failure(
                spec.display_repo_name,
                mode_used.as_str(),
                &msg,
                &msg,
            ));
        }
    }

    let vfs = workspace_vfs_for_root(&root);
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

    let push_res = flm_vcs::JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), &engine_root)
        .and_then(|mut engine| {
            engine.set_ssh_key_vault(vault.clone());
            let clean_files = collect_engine_workspace_files(&engine)?;
            let commit_msg = format!("git push {head_change_id} ({head_commit_id})");
            if spec.is_https_remote
                || mode_used == flm_config::GitSshTransportMode::HttpsSmartGitFallback
            {
                flm_vcs::push_via_smart_http(&spec.canonical_https_uri, &clean_files, &commit_msg)
            } else {
                let parsed_ssh = flm_vcs::SshGitRemoteUrl::parse(url)?;
                let (_sha, _pack) = flm_vcs::build_packv2_from_files(&clean_files, &commit_msg)?;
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

fn dispatch_record_commit(req: &SshVaultRpcEnvelope, workspace_root: &str) -> String {
    let raw_msg = req.message.as_deref().unwrap_or("");
    let clean = if raw_msg.trim().is_empty() {
        "(no description set)"
    } else {
        raw_msg.trim()
    };
    let root = resolve_workspace_root_str(workspace_root);
    let vfs = workspace_vfs_for_root(&root);
    let engine_root = resolve_active_engine_root(vfs.as_ref(), &root);
    if let Err(err) =
        apply_inline_workspace_files(req.files.as_ref(), vfs.as_ref(), &root, &engine_root)
    {
        return to_ssh_rpc_json(&SshVaultErrorResponse::simple(err));
    }
    let mut engine = match flm_vcs::JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), &engine_root) {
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
        .unwrap_or("workspace@local")
        .to_owned();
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

/// Dispatch an SSH Key Vault or Jujutsu/Git VCS JSON RPC request on Web WASM.
#[must_use]
pub fn dispatch_ssh_vault_json(request_json: &str) -> String {
    let req: SshVaultRpcEnvelope = match serde_json::from_str(request_json) {
        Ok(v) => v,
        Err(err) => {
            return to_ssh_rpc_json(&SshVaultErrorResponse::simple(format!(
                "Invalid SSH vault request JSON: {err}"
            )));
        }
    };
    let workspace_root = req.workspace_root.as_str();

    match req.op.as_str() {
        "compute_sha256" => {
            let bytes = if let Some(ref hex_str) = req.hex_bytes {
                match decode_hex_payload(hex_str) {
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
            let digest_hex = crate::hf_hub::compute_sha256_hex(&bytes);
            to_ssh_rpc_json(&SshVaultSha256Response {
                ok: true,
                hex: digest_hex,
            })
        }
        "schema" => to_ssh_rpc_json(&SshVaultSchemaResponse::canonical()),
        "resolve_transport" => ssh_vault_resolve_transport_json(&req),
        "parse_remote" => {
            let url = req.url.as_deref().unwrap_or("");
            match flm_vcs::SshGitRemoteUrl::parse_ssh_or_https(url) {
                Ok(spec) => to_ssh_rpc_json(&SshVaultParseRemoteResponse { ok: true, spec }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
            }
        }
        "list" => {
            let root = resolve_workspace_root_str(workspace_root);
            let vault = flm_vcs::workspace_ssh_vault(&root);
            to_ssh_rpc_json(&SshVaultListKeysResponse {
                ok: true,
                transport_mode: None,
                keys: vault.list_keys(),
            })
        }
        "generate_ed25519" => dispatch_generate_ed25519(&req, workspace_root),
        "import_private_key" => dispatch_import_private_key(&req, workspace_root),
        "delete_key" => {
            let key_id = req.key_id.as_deref().unwrap_or("");
            let root = resolve_workspace_root_str(workspace_root);
            let vault = flm_vcs::workspace_ssh_vault(&root);
            match vault.delete_key(key_id) {
                Ok(deleted) => to_ssh_rpc_json(&SshVaultDeleteKeyResponse { ok: true, deleted }),
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err.to_string())),
            }
        }
        "set_transport_mode" => {
            let mode = req.mode.as_deref().unwrap_or("");
            match mode.parse::<flm_vcs::GitSshTransportMode>() {
                Ok(parsed_mode) => {
                    let root = resolve_workspace_root_str(workspace_root);
                    let vault = flm_vcs::workspace_ssh_vault(&root);
                    vault.set_transport_mode(parsed_mode);
                    to_ssh_rpc_json(&SshVaultTransportModeResponse {
                        ok: true,
                        transport_mode: parsed_mode.as_str().to_owned(),
                    })
                }
                Err(err) => to_ssh_rpc_json(&SshVaultErrorResponse::simple(err)),
            }
        }
        "clear_vault" => {
            let root = resolve_workspace_root_str(workspace_root);
            let vault = flm_vcs::workspace_ssh_vault(&root);
            for k in vault.list_keys() {
                if let Err(err) = vault.delete_key(&k.key_id) {
                    tracing::debug!(error = %err, "delete_key failed in clear_vault");
                }
            }
            vault.set_transport_mode(flm_vcs::GitSshTransportMode::AutoPlatformDefault);
            to_ssh_rpc_json(&SshVaultOkResponse { ok: true })
        }
        "clone" => dispatch_clone(&req, workspace_root),
        "push" => dispatch_push(&req, workspace_root),
        "record_commit" => dispatch_record_commit(&req, workspace_root),
        other => to_ssh_rpc_json(&SshVaultErrorResponse::simple(format!(
            "Unsupported Web WASM SSH vault operation: '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_web_ssh_vault_generate_clone_push_and_commit() {
        let gen_resp: SshVaultKeyAddedResponse = serde_json::from_str(&dispatch_ssh_vault_json(
            r#"{"op":"generate_ed25519","workspace_root":"/workspace/test_web_vault","label":"Web Key","allowed_hosts":["github.com"]}"#,
        ))
        .expect("valid JSON");
        assert!(gen_resp.ok);
        assert!(
            gen_resp
                .descriptor
                .fingerprint_sha256
                .starts_with("SHA256:")
        );

        let unreachable_resp: SshVaultErrorResponse = serde_json::from_str(&dispatch_ssh_vault_json(
            r#"{"op":"clone","workspace_root":"/workspace/test_web_vault","url":"git@github.com:ferrisLM-AI/unreachable.git","is_web":true,"is_mobile":false}"#,
        ))
        .expect("valid JSON");
        assert!(!unreachable_resp.ok);

        let vault = flm_vcs::workspace_ssh_vault("/workspace/test_web_vault");
        let mut seeded_files = BTreeMap::new();
        seeded_files.insert(
            "Cargo.toml".to_owned(),
            b"[package]\nname = \"ferrisLM\"\nversion = \"0.1.0\"\n".to_vec(),
        );
        vault
            .register_virtual_ssh_repository(
                "git@github.com:ferrisLM-AI/ferrisLM.git",
                seeded_files,
            )
            .expect("seed virtual ssh repo");

        let clone_resp: SshVaultCloneSuccessResponse = serde_json::from_str(&dispatch_ssh_vault_json(
            r#"{"op":"clone","workspace_root":"/workspace/test_web_vault","url":"git@github.com:ferrisLM-AI/ferrisLM.git","is_web":true,"is_mobile":false}"#,
        ))
        .expect("valid JSON");
        assert!(clone_resp.ok);
        assert_eq!(clone_resp.repo_name, "ferrisLM");
        assert!(
            clone_resp
                .materialized_files
                .contains_key("ferrisLM/Cargo.toml")
        );

        let commit_resp: SshVaultRecordCommitResponse = serde_json::from_str(&dispatch_ssh_vault_json(
            r##"{"op":"record_commit","workspace_root":"/workspace/test_web_vault","message":"feat: web commit","seq":1,"files":{"ferrisLM/README.md":"# Web Pushed\n"}}"##,
        ))
        .expect("valid JSON");
        assert!(commit_resp.ok);
        assert!(
            commit_resp.commit_record.change_id.starts_with("chg-"),
            "record_commit must commit to a real JjWorkspaceEngine (got change_id={})",
            commit_resp.commit_record.change_id
        );

        let push_resp: SshVaultPushSuccessResponse = serde_json::from_str(&dispatch_ssh_vault_json(
            r#"{"op":"push","workspace_root":"/workspace/test_web_vault","url":"git@github.com:ferrisLM-AI/ferrisLM.git","is_web":false,"is_mobile":true,"head_change_id":"chg-0001","head_commit_id":"abcd1234"}"#,
        ))
        .expect("valid JSON");
        assert!(push_resp.ok);

        let parsed_remote =
            flm_vcs::SshGitRemoteUrl::parse("git@github.com:ferrisLM-AI/ferrisLM.git")
                .expect("parse ssh remote");
        let (_meta, remote_files) = vault
            .broker_ssh_clone(&parsed_remote)
            .expect("broker_ssh_clone after push");
        assert!(
            remote_files.contains_key("README.md")
                || remote_files.contains_key("ferrisLM/README.md"),
            "push must transmit updated workspace files to remote"
        );
    }
}
