#![doc = include_str!("../README.md")]
//! # `flm-vcs`: First-Party Workspace Version Control System (`JjWorkspaceEngine`)
//!
//! In-process Jujutsu (`jj-lib` architecture) workspace VCS engine, snapshot sandwich,
//! path containment sandbox, and algebraic N-way merge engine.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod engine;
pub mod engine_ops;
pub mod git_clone;
pub mod git_compat;
pub mod git_remote_sync;
pub mod git_smart_http;
pub mod merge;
pub mod provenance;
pub mod sandbox;
pub mod ssh;
pub mod ssh_key_io;
pub mod ssh_rpc_types;
pub mod ssh_transport;
pub mod ssh_transport_pack;
pub mod ssh_url;
pub mod ssh_wire_keys;
pub mod store;
pub mod working_copy;

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{Mutex, OnceLock},
};

pub use agent_vcs_core::{
    BLOAT_ALLOWLIST_FILENAME, BinaryMagicKind, BloatGuard, BloatReason, BlobRef,
    DEFAULT_COMMAND_ARG_KEYS, DEFAULT_MAX_COMMITTED_FILE_SIZE_BYTES, DEFAULT_PATH_ARG_KEYS,
    DEFAULT_ROOT_EXCLUDE_PATHS, DEFAULT_SCOPED_IGNORE_FILENAMES, DEFAULT_VCS_METADATA_DIRS,
    DENSE_EXCLUDE_DIR_THRESHOLD, DeletedPathRecovery, IgnoreMatcher, JJ_STORE_BLOBS_DIR_SUBPATH,
    MAGIC_PROBE_LEN, StatBloatCache, TreeManifest, WorkspaceFingerprintEntry,
    compact_exclude_entries, compute_histogram_edit_hunks, compute_sha256_hex,
    compute_tree_fingerprint_fnv1a, detect_binary_magic, extract_script_or_command_with_keys,
    find_latest_path_in_commit_dag, generate_unified_diff,
};
pub use checkpoint::{
    CheckpointId, MAX_CHECKPOINTS_PER_CONVERSATION, MUTATING_TOOL_NAMES, PreservedUntrackedEntry,
    TABLE_WORKSPACE_CHECKPOINTS, WorkspaceCheckpoint, WorkspaceCheckpointStore, is_mutating_tool,
};
pub use engine::{
    ChangeId, CommitId, CommitNode, ConversationRevisionLineage, DiffFileStatus, FileDiffEntry,
    JjWorkspaceEngine, LockedWorkingCopy, MerkleTreeSnapshot, OperationId, OperationRecord,
    QUERY_AT, QUERY_HEAD, QUERY_LATEST, ROOT_CHANGE_ID_HEX, ROOT_COMMIT_ID_HEX,
    ROOT_OPERATION_ID_HEX, ReviewMetadata, STATE_FILE_SUBPATH, SharedFileBytes, TurnVcsGuard,
    VcsBackendKind, VcsError, VcsPersistedState, WorkspaceDiffSummary, compute_tree_digest,
    diff_merkle_trees, restore_paths,
};
pub use git_clone::{
    ClonedWorkspaceSummary, clone_repository_into_vfs, clone_repository_into_vfs_with_ssh_vault,
};
pub use git_compat::JjVcsBoxCommandHandler;
pub use jj_tree_sync::{
    ColocatedGitCommitSpec, DEFAULT_NESTED_GIT_SKIP_DIRS, HealReport, JjTreeSyncError,
    clean_nested_git_dirs, clean_nested_git_dirs_with_skip, heal_corrupt_vcs_state,
    is_git_commit_deeply_intact, is_workspace_vcs_locked, read_git_branch_commit_hex,
    read_git_head_branch, read_git_loose_object, reap_orphan_vcs_locks, split_sha1_fanout,
    with_workspace_vcs_lock, write_colocated_git_commit_pure_rust, write_file_atomic_synced,
    write_git_loose_object_synced,
};
pub use merge::{
    AlgebraicConflictHunk, ConflictResolutionCard, ConflictResolutionStrategy,
    JJ_CONFLICT_CLOSE_MARKER, JJ_CONFLICT_DIFF_MARKER, JJ_CONFLICT_OPEN_MARKER,
    JJ_CONFLICT_PLUS_MARKER, MergedTreeOutcome, merge_commit_trees, three_way_merge_lines,
};
pub use provenance::{
    AGENT_AUTHOR_EMAIL_DOMAIN, EXTERNAL_USER_AGENT_ID, EXTERNAL_USER_EMAIL, EXTERNAL_USER_ROLE,
    FileLineBlame, FileProvenanceEvent, MAX_SCRIPT_SUMMARY_CHARS, TRAILER_FLM_ACTOR_KIND,
    TRAILER_FLM_AGENT_ID, TRAILER_FLM_AGENT_ROLE, TRAILER_FLM_CONVERSATION_ID,
    TRAILER_FLM_SCRIPT_COMMAND, TRAILER_FLM_TOOL_CALL_ID, TRAILER_FLM_TOOL_NAME,
    TRAILER_FLM_TURN_ID, VcsActorKind, VcsAttribution, extract_script_or_command_from_args,
    sanitize_single_line_script,
};
pub use sandbox::{
    LANDLOCK_ACCESS_FS_MAKE_DIR, LANDLOCK_ACCESS_FS_MAKE_REG, LANDLOCK_ACCESS_FS_READ_DIR,
    LANDLOCK_ACCESS_FS_READ_FILE, LANDLOCK_ACCESS_FS_REMOVE_DIR, LANDLOCK_ACCESS_FS_REMOVE_FILE,
    LANDLOCK_ACCESS_FS_TRUNCATE, LANDLOCK_ACCESS_FS_WRITE_FILE, LANDLOCK_CONTAINMENT_WRITE_MASK,
    SANDBOX_ERRNO_EACCES, SandboxPlatformBackend, WorkspaceContainmentSandbox, escape_sbpl_literal,
};
pub use ssh::{
    DEFAULT_GITHUB_HOST, DEFAULT_SSH_PORT, FORBIDDEN_AGENT_SSH_READ_PATTERNS,
    PEM_EC_PRIVATE_KEY_HEADER, PEM_OPENSSH_PRIVATE_KEY_HEADER, PEM_PKCS8_PRIVATE_KEY_HEADER,
    PEM_RSA_PRIVATE_KEY_HEADER, SCRUBBED_AGENT_SSH_ENV_KEYS, SSH_HOST_WILDCARD, SshGitRemoteUrl,
    SshKeyAlgorithm, SshKeyAlgorithmDescriptor, SshKeyMetadata, SshKeyVault,
    SshOrHttpsGitRemoteSpec,
};
pub use ssh_rpc_types::{
    SSH_VAULT_SECURITY_BANNER_DESCRIPTION, SSH_VAULT_SECURITY_BANNER_TITLE,
    SshVaultCloneSuccessResponse, SshVaultCommitRecordDto, SshVaultDeleteKeyResponse,
    SshVaultErrorResponse, SshVaultKeyAddedResponse, SshVaultListKeysResponse, SshVaultOkResponse,
    SshVaultParseRemoteResponse, SshVaultPemHeadersDto, SshVaultPushSuccessResponse,
    SshVaultRecordCommitResponse, SshVaultResolveTransportResponse, SshVaultRpcEnvelope,
    SshVaultSchemaResponse, SshVaultSha256Response, SshVaultTransportModeResponse, to_ssh_rpc_json,
};
pub use ssh_transport::{
    GitSshTransportMode, GitSshTransportRouter, SharedRemoteFileState, SshTransportError,
    build_packv2_from_files, build_smart_http_info_refs_advertisement,
    build_smart_http_upload_pack_request, clone_via_in_process_pure_rust_ssh,
    derive_ed25519_public_key_from_seed, extract_ed25519_seed_and_pubkey_from_openssh_pem,
    negotiate_smart_http_clone, parse_smart_http_info_refs, push_via_in_process_pure_rust_ssh,
    push_via_smart_http, spawn_loopback_smart_http_git_server,
    spawn_loopback_ssh_git_receive_pack_server, spawn_loopback_ssh_git_upload_pack_server,
    spawn_loopback_ssh_git_upload_pack_server_with_tampered_host_sig, unpack_git_packv2_to_files,
    verify_ssh_host_key_signature,
};
pub use store::{
    GIT_DEFAULT_AUTHOR_EMAIL, GIT_DEFAULT_AUTHOR_NAME, JJ_GIT_TARGET_DEFAULT,
    JJ_OP_HEADS_DIR_SUBPATH, JJ_OP_STORE_OPERATIONS_DIR_SUBPATH, JJ_STORE_COMMITS_DIR_SUBPATH,
    JJ_STORE_GIT_TARGET_SUBPATH, JJ_STORE_TREE_MANIFESTS_DIR_SUBPATH, JJ_STORE_TREES_DIR_SUBPATH,
    JJ_STORE_TYPE_GIT, JJ_STORE_TYPE_SIMPLE, JJ_STORE_TYPE_SUBPATH,
    JJ_WORKING_COPY_CHECKOUT_SUBPATH, persist_jj_and_git_stores, sync_colocated_git_repo,
};

/// Canonical crate version string derived from `Cargo.toml` (`CARGO_PKG_VERSION`).
pub const FLM_VCS_PKG_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Canonical `SSHv2` client identification banner string (`SSH-2.0-flm_vcs_<version>`).
pub const SSH_CLIENT_BANNER_STR: &str = concat!("SSH-2.0-flm_vcs_", env!("CARGO_PKG_VERSION"));

/// Canonical Git Smart-Protocol agent capability token (`agent=flm-vcs/<version>`).
pub const GIT_AGENT_CAPABILITY: &str = concat!("agent=flm-vcs/", env!("CARGO_PKG_VERSION"));

fn global_workspace_vault_registry() -> &'static Mutex<BTreeMap<String, SshKeyVault>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<String, SshKeyVault>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn normalize_workspace_vault_key(workspace_root: &str) -> String {
    workspace_root.trim_end_matches(['/', '\\']).to_owned()
}

/// Returns the [`SshKeyVault`] associated with `workspace_root`.
#[must_use]
pub fn workspace_ssh_vault(workspace_root: &str) -> SshKeyVault {
    let key = normalize_workspace_vault_key(workspace_root);
    let mut guard = global_workspace_vault_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.entry(key).or_default().clone()
}

/// Binds an explicit [`SshKeyVault`] to `workspace_root`.
pub fn set_workspace_ssh_vault(workspace_root: &str, vault: SshKeyVault) {
    let key = normalize_workspace_vault_key(workspace_root);
    let mut guard = global_workspace_vault_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(key, vault);
}

impl JjWorkspaceEngine {
    /// Returns the out-of-sandbox [`SshKeyVault`] broker attached to this workspace.
    #[must_use]
    pub fn ssh_key_vault(&self) -> SshKeyVault {
        workspace_ssh_vault(&self.workspace_root)
    }

    /// Attaches an explicit [`SshKeyVault`] broker to this workspace.
    pub fn set_ssh_key_vault(&self, vault: SshKeyVault) {
        set_workspace_ssh_vault(&self.workspace_root, vault);
    }

    fn execute_ssh_keygen_applet(
        &self,
        args: &[String],
    ) -> Result<flm_box::CommandOutput, flm_box::BoxError> {
        use flm_box::{BoxError, CommandOutput, parse_ssh_keygen_args};

        let parsed = parse_ssh_keygen_args(args)?;
        let vault = self.ssh_key_vault();
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| match u64::try_from(d.as_millis()) {
                Ok(val) => val,
                Err(err) => {
                    tracing::trace!(error = %err, "unix epoch millis exceeded u64");
                    u64::MAX
                }
            });
        let meta = vault
            .generate_ed25519_keypair(
                &parsed.label,
                parsed.allowed_hosts,
                parsed.label.as_bytes(),
                now_ms,
            )
            .map_err(|err| BoxError::IoError {
                path: self.workspace_root.clone(),
                detail: err.to_string(),
            })?;
        Ok(CommandOutput::success(format!(
            "Generated write-only ssh-ed25519 keypair in SshKeyVault:\n  Key ID      : {}\n  Label       : {}\n  Fingerprint : {}\n  Public Key  : {}\n  Hosts       : {}\n",
            meta.key_id,
            meta.label,
            meta.fingerprint_sha256,
            meta.public_key_openssh,
            meta.allowed_hosts.join(", ")
        )))
    }

    fn execute_jj_ssh_applet(
        &self,
        args: &[String],
    ) -> Result<flm_box::CommandOutput, flm_box::BoxError> {
        use flm_box::{
            APPLET_JJ_SSH, APPLET_SSH_KEYGEN, BoxError, CommandOutput, FLAG_LIST_PUBLIC_KEYS,
            SUBCMD_KEYGEN, SUBCMD_LIST, SUBCMD_MODE, SUBCMD_STATUS,
        };

        let sub = args.first().map_or(SUBCMD_STATUS, String::as_str);
        let tail = args.get(1..).unwrap_or(&[]);
        match sub {
            SUBCMD_STATUS | SUBCMD_LIST => {
                Ok(self.format_ssh_vault_status(tail.iter().any(|a| a == FLAG_LIST_PUBLIC_KEYS)))
            }
            SUBCMD_MODE => {
                let vault = self.ssh_key_vault();
                if let Some(raw_mode) = tail.first() {
                    let parsed = raw_mode.parse::<GitSshTransportMode>().map_err(|err| {
                        BoxError::InvalidArgument {
                            applet: APPLET_JJ_SSH.to_owned(),
                            detail: err,
                        }
                    })?;
                    vault.set_transport_mode(parsed);
                }
                Ok(CommandOutput::success(format!(
                    "Configured Transport : {}\n",
                    vault.transport_mode().as_str()
                )))
            }
            SUBCMD_KEYGEN => self.execute_ssh_applet(APPLET_SSH_KEYGEN, tail),
            other => Err(BoxError::InvalidArgument {
                applet: APPLET_JJ_SSH.to_owned(),
                detail: format!(
                    "unknown subcommand '{other}': expected '{SUBCMD_STATUS}', '{SUBCMD_MODE}', or '{SUBCMD_KEYGEN}'"
                ),
            }),
        }
    }

    /// Executes `ssh`, `ssh-keygen`, `ssh-add`, or `jj ssh <status|mode|keygen>` against this
    /// workspace's write-only [`SshKeyVault`], using the canonical CLI parsers from [`flm_box::ssh_cli`].
    ///
    /// # Errors
    ///
    /// Returns [`flm_box::BoxError`] if arguments are invalid or key generation fails.
    pub fn execute_ssh_applet(
        &self,
        applet: &str,
        args: &[String],
    ) -> Result<flm_box::CommandOutput, flm_box::BoxError> {
        use flm_box::{
            BoxError, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS, SshAddCliAction,
            SshAppletKind, SshCliAction, parse_ssh_add_args, parse_ssh_cli_args,
        };

        match SshAppletKind::try_from_vcs_or_ssh_str(applet) {
            Some(SshAppletKind::SshKeygen) => self.execute_ssh_keygen_applet(args),
            Some(SshAppletKind::SshAdd) => match parse_ssh_add_args(args)? {
                SshAddCliAction::DeleteAllIdentities => {
                    let vault = self.ssh_key_vault();
                    for k in vault.list_keys() {
                        if let Err(err) = vault.delete_key(&k.key_id) {
                            tracing::warn!(
                                key_id = %k.key_id,
                                error = %err,
                                "Failed deleting SSH key from vault"
                            );
                        }
                    }
                    Ok(CommandOutput::success(
                        "All identities removed from write-only SshKeyVault.\n".to_owned(),
                    ))
                }
                SshAddCliAction::ListFingerprints => Ok(self.format_ssh_vault_status(false)),
                SshAddCliAction::ListPublicKeys => Ok(self.format_ssh_vault_status(true)),
            },
            Some(SshAppletKind::Ssh) => match parse_ssh_cli_args(args)? {
                SshCliAction::Version => Ok(CommandOutput::success(format!(
                    "{SSH_CLIENT_BANNER_STR} (Pure-Rust curve25519-sha256 + ssh-ed25519 + aes128-gcm@openssh.com)\n"
                ))),
                SshCliAction::PrintConfig { host } => {
                    let mode = self.ssh_key_vault().transport_mode();
                    Ok(CommandOutput::success(format!(
                        "host {host}\nuser git\nport 22\nkexalgorithms curve25519-sha256\nhostkeyalgorithms ssh-ed25519\nciphers aes128-gcm@openssh.com\nflmtransportmode {}\n",
                        mode.as_str()
                    )))
                }
                SshCliAction::TestConnection { target } => {
                    let host = target
                        .split_once('@')
                        .map_or(target.as_str(), |(_u, h)| h)
                        .trim();
                    if let Some(key) = self.ssh_key_vault().select_key_for_host(host) {
                        Ok(CommandOutput {
                            stdout: format!(
                                "Hi! You've successfully authenticated to {host} via write-only SshKeyVault key '{}' ({}).\n",
                                key.label, key.fingerprint_sha256
                            ),
                            stderr: String::new(),
                            exit_code: EXIT_CODE_SUCCESS,
                        })
                    } else {
                        Ok(CommandOutput {
                            stdout: String::new(),
                            stderr: format!(
                                "{target}: Permission denied (publickey). No key in write-only SshKeyVault is authorized for '{host}'.\n"
                            ),
                            exit_code: EXIT_CODE_ERROR,
                        })
                    }
                }
            },
            Some(SshAppletKind::JjSsh) => self.execute_jj_ssh_applet(args),
            None => Err(BoxError::InvalidArgument {
                applet: applet.to_owned(),
                detail: format!("unsupported SSH applet '{applet}'"),
            }),
        }
    }

    fn format_ssh_vault_status(&self, print_public_lines: bool) -> flm_box::CommandOutput {
        let vault = self.ssh_key_vault();
        let mode = vault.transport_mode();
        let keys = vault.list_keys();
        if keys.is_empty() {
            return flm_box::CommandOutput::success(format!(
                "Transport Mode : {}\nThe agent has no identities in SshKeyVault.\n",
                mode.as_str()
            ));
        }
        let mut out = if print_public_lines {
            String::new()
        } else {
            format!("Transport Mode : {}\n", mode.as_str())
        };
        for k in keys {
            if print_public_lines {
                let _fmt = writeln!(out, "{}", k.public_key_openssh);
            } else {
                let _fmt = writeln!(
                    out,
                    "256 {} {} ({}) [hosts: {}] (WRITE-ONLY VAULT)",
                    k.fingerprint_sha256,
                    k.label,
                    k.algorithm.openssh_key_type(),
                    k.allowed_hosts.join(",")
                );
            }
        }
        flm_box::CommandOutput::success(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_box::{BoxEnv, BoxVfs, InMemoryBoxVfs, execute_pipeline};

    use super::*;

    #[test]
    fn test_turn_vcs_guard_snapshot_sandwich_and_native_colocated_backend() -> Result<(), VcsError>
    {
        let temp_dir = tempfile::tempdir().map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: "tempdir".to_owned(),
                detail: err.to_string(),
            })
        })?;
        let host_path_str = temp_dir.path().to_string_lossy().into_owned();
        let mut engine = JjWorkspaceEngine::new_native_colocated(&host_path_str, "/workspace")?;
        assert_eq!(engine.backend_kind(), VcsBackendKind::ColocatedNativeGit);

        let guard = engine.begin_tool_step()?;
        // Simulate an external python/shell subprocess writing directly to the OS filesystem
        // (bypassing file_write tool wrappers):
        let direct_file = temp_dir.path().join("script_out.rs");
        std::fs::write(&direct_file, b"fn main() {}\n").map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: direct_file.display().to_string(),
                detail: err.to_string(),
            })
        })?;

        let summary = engine.finish_tool_step(&guard)?;
        assert_ne!(summary.commit_before, summary.commit_after);
        assert_eq!(summary.files.len(), 1);
        let entry = summary
            .files
            .first()
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "expected 1 diff entry".to_owned(),
            })?;
        assert_eq!(entry.path, "/workspace/script_out.rs");
        assert_eq!(entry.status, DiffFileStatus::Added);
        assert_eq!(entry.lines_added, 1);
        assert!(entry.unified_diff.contains("+fn main() {}"));
        Ok(())
    }

    #[test]
    fn test_workspace_containment_sandbox_enforces_landlock_and_path_boundaries()
    -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let sandbox = WorkspaceContainmentSandbox::new("/workspace", "turn-001");
        assert_ne!(
            sandbox.landlock_write_access_mask() & LANDLOCK_ACCESS_FS_WRITE_FILE,
            0
        );
        assert!(
            sandbox
                .generate_seatbelt_profile()
                .contains("(deny file-write*)")
        );

        let mut env = BoxEnv::new("/workspace");
        // Attempt to escape workspace via `~/.flm_escape_test` must fail with EACCES
        let escape_res =
            sandbox.execute_sandboxed_command("touch ~/.flm_escape_test", vfs.as_ref(), &mut env);
        assert!(matches!(
            escape_res,
            Err(VcsError::SandboxAccessDenied { ref errno_code, .. }) if errno_code == SANDBOX_ERRNO_EACCES
        ));

        // Write inside workspace succeeds and is captured by JjWorkspaceEngine
        let guard = engine.begin_tool_step()?;
        let ok_out = sandbox.execute_sandboxed_command(
            "touch ./inside_workspace.txt",
            vfs.as_ref(),
            &mut env,
        )?;
        assert!(ok_out.is_success());
        let diff = engine.finish_tool_step(&guard)?;
        assert_eq!(diff.files.len(), 1);
        assert_eq!(
            diff.files.first().map(|f| f.path.as_str()),
            Some("/workspace/inside_workspace.txt")
        );
        Ok(())
    }

    #[test]
    fn test_conversational_branching_checkout_commit_and_restore_paths() -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        vfs.write_file("/workspace/shared.rs", b"pub const VERSION: u32 = 1;\n")?;
        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let base_commit = engine.jj_commit_id().clone();

        // Branch 1: Create File A and update shared.rs
        let guard_b1 = engine.begin_tool_step()?;
        vfs.write_file("/workspace/file_a.rs", b"pub fn branch_one() {}\n")?;
        vfs.write_file("/workspace/shared.rs", b"pub const VERSION: u32 = 2;\n")?;
        let _diff_b1 = engine.finish_tool_step(&guard_b1)?;
        let lineage_b1 = engine.current_lineage();
        assert_eq!(lineage_b1.jj_commit_id(), engine.jj_commit_id());
        assert_eq!(lineage_b1.jj_change_id(), engine.jj_change_id());

        // Switch to sibling Branch 2 rooted at base_commit
        let _branch2_start = engine.create_branch_from(&base_commit, "fork branch 2")?;
        assert!(!vfs.exists("/workspace/file_a.rs"));
        assert_eq!(
            vfs.read_to_string("/workspace/shared.rs")?,
            "pub const VERSION: u32 = 1;\n"
        );

        let guard_b2 = engine.begin_tool_step()?;
        vfs.write_file("/workspace/file_b.rs", b"pub fn branch_two() {}\n")?;
        let _diff_b2 = engine.finish_tool_step(&guard_b2)?;
        let lineage_b2 = engine.current_lineage();

        // Checkout Branch 1 -> File A exists, File B is gone
        let _tree_b1 = engine.checkout_commit(lineage_b1.jj_commit_id())?;
        assert!(vfs.exists("/workspace/file_a.rs"));
        assert!(!vfs.exists("/workspace/file_b.rs"));

        // Revert only `shared.rs` from `base_commit` while keeping `file_a.rs`
        let restored = engine.restore_paths(&["/workspace/shared.rs".to_owned()], &base_commit)?;
        assert_eq!(restored, vec!["/workspace/shared.rs".to_owned()]);
        assert_eq!(
            vfs.read_to_string("/workspace/shared.rs")?,
            "pub const VERSION: u32 = 1;\n"
        );
        assert!(vfs.exists("/workspace/file_a.rs"));

        // Checkout Branch 2 -> File B exists, File A is gone
        let _tree_b2 = engine.checkout_commit(lineage_b2.jj_commit_id())?;
        assert!(vfs.exists("/workspace/file_b.rs"));
        assert!(!vfs.exists("/workspace/file_a.rs"));
        Ok(())
    }

    #[test]
    fn test_subagent_swarm_merge_commit_trees_clean_and_algebraic_conflicts() -> Result<(), VcsError>
    {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        vfs.write_file(
            "/workspace/src/shared.rs",
            b"fn header() { /* v0 */ }\nfn middle() { /* unchanged */ }\nfn footer() { /* v0 */ }\n",
        )?;
        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let c0 = engine.jj_commit_id().clone();

        // Subagent 1 modifies line 1 (header) and adds src/a.rs
        let _sa1 = engine.create_branch_from(&c0, "subagent 1")?;
        let g1 = engine.begin_tool_step()?;
        vfs.write_file(
            "/workspace/src/shared.rs",
            b"fn header() { /* subagent_1 */ }\nfn middle() { /* unchanged */ }\nfn footer() { /* v0 */ }\n",
        )?;
        vfs.write_file("/workspace/src/a.rs", b"pub const A: usize = 1;\n")?;
        let d1 = engine.finish_tool_step(&g1)?;
        let c1 = d1.commit_after;

        // Subagent 2 modifies line 3 (footer) and adds src/b.rs
        let _sa2 = engine.create_branch_from(&c0, "subagent 2")?;
        let g2 = engine.begin_tool_step()?;
        vfs.write_file(
            "/workspace/src/shared.rs",
            b"fn header() { /* v0 */ }\nfn middle() { /* unchanged */ }\nfn footer() { /* subagent_2 */ }\n",
        )?;
        vfs.write_file("/workspace/src/b.rs", b"pub const B: usize = 2;\n")?;
        let d2 = engine.finish_tool_step(&g2)?;
        let c2 = d2.commit_after;

        // Clean 3-way merge of disjoint hunks in src/shared.rs + src/a.rs + src/b.rs
        let (_merged_cid, clean_outcome) = engine.merge_subagent_commits(&c0, &[c1.clone(), c2])?;
        assert!(!clean_outcome.has_conflict());
        assert!(clean_outcome.conflict_card.is_none());
        assert_eq!(
            vfs.read_to_string("/workspace/src/shared.rs")?,
            "fn header() { /* subagent_1 */ }\nfn middle() { /* unchanged */ }\nfn footer() { /* subagent_2 */ }\n"
        );
        assert!(vfs.exists("/workspace/src/a.rs"));
        assert!(vfs.exists("/workspace/src/b.rs"));

        // Now test overlapping line edits producing an algebraic conflict tree
        let _sa3 = engine.create_branch_from(&c0, "subagent 3 conflicting header")?;
        let g3 = engine.begin_tool_step()?;
        vfs.write_file(
            "/workspace/src/shared.rs",
            b"fn header() { /* conflicting_subagent_3 */ }\nfn middle() { /* unchanged */ }\nfn footer() { /* v0 */ }\n",
        )?;
        let d3 = engine.finish_tool_step(&g3)?;
        let c3 = d3.commit_after;

        let (_conflict_cid, conflict_outcome) = engine.merge_subagent_commits(&c0, &[c1, c3])?;
        assert!(conflict_outcome.has_conflict());
        assert!(conflict_outcome.tree.has_conflict());
        let card = conflict_outcome
            .conflict_card
            .ok_or_else(|| VcsError::InvalidOperation {
                detail: "expected ConflictResolutionCard".to_owned(),
            })?;
        assert_eq!(
            card.conflicted_paths,
            vec!["/workspace/src/shared.rs".to_owned()]
        );
        let merged_text = vfs.read_to_string("/workspace/src/shared.rs")?;
        assert!(merged_text.contains(JJ_CONFLICT_OPEN_MARKER));
        assert!(merged_text.contains(JJ_CONFLICT_DIFF_MARKER));
        assert!(merged_text.contains(JJ_CONFLICT_CLOSE_MARKER));
        Ok(())
    }

    #[test]
    fn test_restore_operation_durable_crash_recovery() -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        vfs.write_file(
            "/workspace/src/main.rs",
            b"fn main() { println!(\"stable\"); }\n",
        )?;
        vfs.write_file("/workspace/src/keep.rs", b"pub const KEEP: bool = true;\n")?;

        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let guard = engine.begin_tool_step()?;
        let pre_edit_op_id = guard.op_before.clone();
        let expected_tree_digest = engine
            .get_commit(&guard.commit_before)
            .ok_or_else(|| VcsError::CommitNotFound {
                commit_id: guard.commit_before.0.clone(),
            })?
            .tree
            .tree_digest
            .clone();

        // Simulate a multi-file shell mutation that gets killed mid-flight
        let mut env = BoxEnv::new("/workspace");
        let _partial = execute_pipeline(
            "sed -i 's/stable/corrupted_half_write/g' src/main.rs && rm src/keep.rs && touch src/orphan_half.tmp",
            vfs.as_ref(),
            &mut env,
        )?;
        assert!(!vfs.exists("/workspace/src/keep.rs"));
        assert!(vfs.exists("/workspace/src/orphan_half.tmp"));

        // Cold-start recovery calls `restore_operation(pre_edit_op_id)`
        let restored_commit = engine.restore_operation(&pre_edit_op_id)?;
        assert_eq!(restored_commit, guard.commit_before);
        assert_eq!(
            vfs.read_to_string("/workspace/src/main.rs")?,
            "fn main() { println!(\"stable\"); }\n"
        );
        assert_eq!(
            vfs.read_to_string("/workspace/src/keep.rs")?,
            "pub const KEEP: bool = true;\n"
        );
        assert!(!vfs.exists("/workspace/src/orphan_half.tmp"));

        let post_restore_snapshot = engine.lock_working_copy().snapshot()?;
        assert_eq!(post_restore_snapshot.tree_digest, expected_tree_digest);
        Ok(())
    }

    #[test]
    fn test_multi_actor_and_script_provenance_history_and_line_blame() -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        let mut engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;

        // 1. Simulate an external human/IDE creating `src/lib.rs` before the agent's tool step runs:
        vfs.write_file(
            "/workspace/src/lib.rs",
            b"pub const HUMAN_HEADER: u32 = 1;
",
        )?;

        // 2. Primary Agent runs a `python` script tool that appends a generated function:
        let py_args = serde_json::json!({
            "command": r#"python3 -c 'open("src/lib.rs", "a").write("pub fn from_python_script() {}\n")'"#
        });
        let primary_attr = VcsAttribution::from_tool_invocation(
            VcsActorKind::PrimaryAgent,
            "agent-main",
            "Primary Agent",
            (Some("conv-42".to_owned()), Some("turn-1".to_owned())),
            "python",
            "call-py-01",
            &py_args,
        );
        assert_eq!(primary_attr.git_author_name(), "Primary Agent [python]");
        assert_eq!(primary_attr.git_author_email(), "agent-main@ferrislm.ai");
        assert!(
            primary_attr
                .script_or_command
                .as_deref()
                .is_some_and(|s| s.contains("python3 -c"))
        );

        let guard1 = engine.begin_tool_step_with_attribution(Some(primary_attr))?;
        vfs.write_file(
            "/workspace/src/lib.rs",
            b"pub const HUMAN_HEADER: u32 = 1;
pub fn from_python_script() {}
",
        )?;
        let summary1 = engine.finish_tool_step(&guard1)?;
        assert_eq!(
            summary1.attribution.as_ref().map(|a| a.actor_kind),
            Some(VcsActorKind::PrimaryAgent)
        );

        // 3. Subagent runs `edit_file` to add a subagent helper line:
        let sub_args = serde_json::json!({
            "path": "/workspace/src/lib.rs"
        });
        let sub_attr = VcsAttribution::from_tool_invocation(
            VcsActorKind::Subagent,
            "subagent:reviewer-7",
            "Code Reviewer",
            (Some("conv-42".to_owned()), Some("turn-2".to_owned())),
            "edit_file",
            "call-edit-02",
            &sub_args,
        );
        let guard2 = engine.begin_tool_step_with_attribution(Some(sub_attr))?;
        vfs.write_file(
            "/workspace/src/lib.rs",
            b"pub const HUMAN_HEADER: u32 = 1;
pub fn from_python_script() {}
pub fn from_subagent_reviewer() {}
",
        )?;
        let _summary2 = engine.finish_tool_step(&guard2)?;
        verify_provenance_history_and_blame(&engine)
    }

    fn verify_provenance_history_and_blame(engine: &JjWorkspaceEngine) -> Result<(), VcsError> {
        let history = engine.file_provenance_history("/workspace/src/lib.rs")?;
        assert_eq!(history.len(), 3);

        let ev0 = history.first().ok_or_else(|| VcsError::InvalidOperation {
            detail: "missing ev0".to_owned(),
        })?;
        assert_eq!(ev0.status, DiffFileStatus::Added);
        assert_eq!(
            ev0.attribution.as_ref().map(|a| a.actor_kind),
            Some(VcsActorKind::ExternalUser)
        );
        assert!(
            ev0.unified_diff
                .contains("+pub const HUMAN_HEADER: u32 = 1;")
        );

        let ev1 = history.get(1).ok_or_else(|| VcsError::InvalidOperation {
            detail: "missing ev1".to_owned(),
        })?;
        assert_eq!(ev1.status, DiffFileStatus::Modified);
        assert_eq!(
            ev1.attribution.as_ref().map(|a| (
                a.actor_kind,
                a.agent_id.as_str(),
                a.tool_name.as_deref()
            )),
            Some((VcsActorKind::PrimaryAgent, "agent-main", Some("python")))
        );
        assert!(ev1.description.contains("Flm-Script: python3 -c"));
        assert!(ev1.unified_diff.contains("+pub fn from_python_script() {}"));

        let ev2 = history.get(2).ok_or_else(|| VcsError::InvalidOperation {
            detail: "missing ev2".to_owned(),
        })?;
        assert_eq!(ev2.status, DiffFileStatus::Modified);
        assert_eq!(
            ev2.attribution.as_ref().map(|a| (
                a.actor_kind,
                a.agent_id.as_str(),
                a.tool_name.as_deref()
            )),
            Some((
                VcsActorKind::Subagent,
                "subagent:reviewer-7",
                Some("edit_file")
            ))
        );

        let blames = engine.blame_file("/workspace/src/lib.rs")?;
        assert_eq!(blames.len(), 3);
        assert_eq!(
            blames
                .first()
                .and_then(|b| b.attribution.as_ref().map(|a| a.actor_kind)),
            Some(VcsActorKind::ExternalUser)
        );
        assert_eq!(
            blames.get(1).and_then(|b| b
                .attribution
                .as_ref()
                .map(|a| (a.actor_kind, a.tool_name.as_deref()))),
            Some((VcsActorKind::PrimaryAgent, Some("python")))
        );
        assert_eq!(
            blames.get(2).and_then(|b| b
                .attribution
                .as_ref()
                .map(|a| (a.actor_kind, a.agent_id.as_str()))),
            Some((VcsActorKind::Subagent, "subagent:reviewer-7"))
        );
        Ok(())
    }

    #[test]
    fn test_ssh_git_clone_via_write_only_vault_and_agent_private_key_read_block()
    -> Result<(), VcsError> {
        let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
        let vault = SshKeyVault::new();
        vault.set_allow_desktop_ssh_agent(false);
        set_workspace_ssh_vault("/workspace", vault.clone());

        let engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace")?;
        let engine_arc = Arc::new(Mutex::new(engine));
        let mut env = BoxEnv::new("/workspace");
        env.external_handler = Some(Arc::new(JjVcsBoxCommandHandler::new(Arc::clone(
            &engine_arc,
        ))));

        // 1. Attempting `jj git clone git@github.com:ferrislm/secret-repo.git` before adding a key must fail with Permission denied (publickey)
        let unauthorized_clone = clone_repository_into_vfs_with_ssh_vault(
            "git@github.com:ferrislm/secret-repo.git",
            "/workspace/secret-repo",
            None,
            Arc::clone(&vfs),
            Some(&vault),
        );
        assert!(matches!(
            unauthorized_clone,
            Err(VcsError::SandboxAccessDenied { ref errno_code, .. }) if errno_code == SANDBOX_ERRNO_EACCES
        ));

        // 2. Register a virtual SSH repo and add an Ed25519 key for `github.com` in the write-only vault
        let mut remote_files = BTreeMap::new();
        remote_files.insert(
            "src/main.rs".to_owned(),
            b"fn main() { println!(\"cloned over ssh\"); }\n".to_vec(),
        );
        let _parsed_remote = vault.register_virtual_ssh_repository(
            "git@github.com:ferrislm/secret-repo.git",
            remote_files,
        )?;
        let key_meta = vault.generate_ed25519_keypair(
            "App Deploy Key",
            vec!["github.com".to_owned()],
            b"deterministic-test-entropy-2026",
            1_758_800_000_000,
        )?;
        assert!(key_meta.public_key_openssh.starts_with("ssh-ed25519 "));
        assert!(key_meta.fingerprint_sha256.starts_with("SHA256:"));
        // Metadata JSON must NEVER contain the private key header
        let serialized_meta =
            serde_json::to_string(&key_meta).map_err(|err| VcsError::InvalidOperation {
                detail: err.to_string(),
            })?;
        assert!(!serialized_meta.contains(PEM_OPENSSH_PRIVATE_KEY_HEADER));

        // 3. Agent executes `jj git clone git@github.com:ferrislm/secret-repo.git` inside the sandbox
        let sandbox = WorkspaceContainmentSandbox::new("/workspace", "turn-ssh-01");
        env.vars.insert(
            "SSH_PRIVATE_KEY".to_owned(),
            "-----BEGIN OPENSSH PRIVATE KEY-----\nLEAKED\n".to_owned(),
        );
        let clone_out = sandbox.execute_sandboxed_command(
            "jj git clone git@github.com:ferrislm/secret-repo.git",
            vfs.as_ref(),
            &mut env,
        )?;
        assert!(clone_out.is_success());
        assert!(clone_out.stdout.contains(&key_meta.fingerprint_sha256));
        assert!(vfs.exists("/workspace/secret-repo/src/main.rs"));
        // Verify `SSH_PRIVATE_KEY` was scrubbed from `BoxEnv` before command execution
        assert!(!env.vars.contains_key("SSH_PRIVATE_KEY"));

        // 4. Verify the agent CANNOT read private keys (`~/.ssh/id_ed25519`, `/tmp/flm-ssh-vault/...`)
        for forbidden_cmd in [
            "cat ~/.ssh/id_ed25519",
            "cat ~/.ssh/id_rsa",
            "grep PRIVATE /tmp/flm-ssh-vault/key.pem",
            "cat /tmp/flm-ssh-broker-123456/id_broker_key",
            "cat /var/vault/sshkey-abcdef0123456789.pem",
            "head /etc/ssh/ssh_host_ed25519_key",
        ] {
            let read_attempt =
                sandbox.execute_sandboxed_command(forbidden_cmd, vfs.as_ref(), &mut env);
            assert!(
                matches!(
                    read_attempt,
                    Err(VcsError::SandboxAccessDenied { ref errno_code, .. }) if errno_code == SANDBOX_ERRNO_EACCES
                ),
                "expected EACCES when agent attempts `{forbidden_cmd}`, got: {read_attempt:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_pure_rust_in_sandbox_sshv2_and_https_packv2_clone() -> Result<(), VcsError> {
        let raw_vfs = InMemoryBoxVfs::new("/workspace_sshv2");
        let mut web_files = BTreeMap::new();
        web_files.insert(
            "index.ts".to_owned(),
            b"export const webCloneOk = true;\n".to_vec(),
        );
        let (_commit_sha, packv2_bytes) =
            build_packv2_from_files(&web_files, "Web HTTPS PACKv2 commit")?;
        raw_vfs.register_http_response("https://github.com/ferrislm/web-repo.git", packv2_bytes)?;

        let vfs: Arc<dyn BoxVfs> = Arc::new(raw_vfs);
        let engine = JjWorkspaceEngine::new_box_vfs(Arc::clone(&vfs), "/workspace_sshv2")?;
        let engine_arc = Arc::new(Mutex::new(engine));
        let mut env = BoxEnv::new("/workspace_sshv2");
        env.external_handler = Some(Arc::new(JjVcsBoxCommandHandler::new(Arc::clone(
            &engine_arc,
        ))));

        // 1. Generate a real Ed25519 keypair in the write-only vault (`ring::signature::Ed25519KeyPair`)
        let vault = SshKeyVault::new();
        vault.set_transport_mode(GitSshTransportMode::InProcessPureRustSsh);
        vault.register_known_host(
            "127.0.0.1",
            ssh_transport::loopback_sshd_test_host_pubkey()?,
        );
        set_workspace_ssh_vault("/workspace_sshv2", vault.clone());

        let key_meta = vault.generate_ed25519_keypair(
            "In-Sandbox Mobile/Desktop Ed25519 Key",
            vec!["127.0.0.1".to_owned()],
            b"pure-rust-sshv2-loopback-seed-2026",
            1_758_800_123_000,
        )?;
        // Extract the 32-byte public key from `key_meta.public_key_openssh` to register on the loopback SSHv2 server
        let pub_wire = {
            use base64::Engine as _;
            let b64_part = key_meta
                .public_key_openssh
                .split_whitespace()
                .nth(1)
                .unwrap_or("");
            base64::engine::general_purpose::STANDARD
                .decode(b64_part)
                .expect("valid base64 OpenSSH public key")
        };
        assert!(pub_wire.len() >= 51);
        let mut authorized_pubkey = [0u8; 32];
        authorized_pubkey.copy_from_slice(&pub_wire[pub_wire.len() - 32..]);

        // 2. Spawn the real encrypted SSHv2 (`curve25519-sha256` + `aes128-gcm@openssh.com` + `ssh-ed25519`)
        //    + `git-upload-pack` (`PACKv2` zlib stream) server on `127.0.0.1:0`
        let mut remote_repo_files = BTreeMap::new();
        remote_repo_files.insert(
            "Cargo.toml".to_owned(),
            b"[package]\nname = \"pure-rust-ssh\"\nversion = \"0.1.0\"\n".to_vec(),
        );
        remote_repo_files.insert(
            "src/lib.rs".to_owned(),
            b"pub fn ssh_handshake_ok() -> bool { true }\n".to_vec(),
        );
        let addr =
            spawn_loopback_ssh_git_upload_pack_server(authorized_pubkey, &remote_repo_files)?;
        vault.register_known_host(
            &format!("[127.0.0.1]:{}", addr.port()),
            ssh_transport::loopback_sshd_test_host_pubkey()?,
        );

        // 3. Execute `jj git clone ssh://git@127.0.0.1:<port>/ferrislm/pure-rust-ssh.git`
        //    This runs 100% in-process in Rust over TCP (zero `git` or `ssh` subprocesses!)
        let ssh_url = format!(
            "ssh://git@127.0.0.1:{}/ferrislm/pure-rust-ssh.git",
            addr.port()
        );
        let sandbox = WorkspaceContainmentSandbox::new("/workspace_sshv2", "turn-pure-rust-ssh");
        let clone_res = sandbox.execute_sandboxed_command(
            &format!("jj git clone {ssh_url}"),
            vfs.as_ref(),
            &mut env,
        )?;
        assert!(clone_res.is_success(), "clone stdout/stderr: {clone_res:?}");
        assert!(vfs.exists("/workspace_sshv2/pure-rust-ssh/Cargo.toml"));
        assert!(vfs.exists("/workspace_sshv2/pure-rust-ssh/src/lib.rs"));
        let lib_rs = vfs.read_to_string("/workspace_sshv2/pure-rust-ssh/src/lib.rs")?;
        assert!(lib_rs.contains("ssh_handshake_ok"));

        // 4. Also verify HTTPS Smart-HTTP `PACKv2` clone (`https://github.com/ferrislm/web-repo.git`)
        //    for Web (`wasm32`) / HTTPS environments!
        let https_clone = sandbox.execute_sandboxed_command(
            "jj git clone https://github.com/ferrislm/web-repo.git",
            vfs.as_ref(),
            &mut env,
        )?;
        assert!(https_clone.is_success());
        assert!(vfs.exists("/workspace_sshv2/web-repo/index.ts"));
        Ok(())
    }

    #[test]
    fn test_packv2_checksum_verification_and_tampered_rejection() -> Result<(), VcsError> {
        use std::collections::BTreeMap;

        let mut files = BTreeMap::new();
        files.insert(
            "src/lib.rs".to_owned(),
            b"pub const INTEGRITY: u32 = 1;\n".to_vec(),
        );
        let (_commit_sha, mut pack_bytes) =
            build_packv2_from_files(&files, "Verify PACKv2 SHA-1 checksum")?;

        // Valid pack unpacks cleanly
        let unpacked = unpack_git_packv2_to_files(&pack_bytes)?;
        assert_eq!(
            unpacked.get("src/lib.rs").map(Vec::as_slice),
            Some(&b"pub const INTEGRITY: u32 = 1;\n"[..])
        );

        // Tampering with the trailing 20-byte SHA-1 checksum must fail loudly
        if let Some(last) = pack_bytes.last_mut() {
            *last ^= 0xFF;
        }
        let tampered_res = unpack_git_packv2_to_files(&pack_bytes);
        assert!(
            matches!(tampered_res, Err(VcsError::InvalidOperation { ref detail }) if detail.contains("checksum mismatch")),
            "expected checksum mismatch error on tampered PACKv2, got: {tampered_res:?}"
        );
        Ok(())
    }
}
