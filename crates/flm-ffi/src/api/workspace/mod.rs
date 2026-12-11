#![forbid(unsafe_code)]
//! Sandboxed multi-root workspace filesystem, storage inspection, and write-only SSH key vault API.

pub mod ssh_vault;
pub use flm_chat::workspace::{
    WorkspaceEntry, WorkspaceError, WorkspaceFileContent, WorkspaceRoot, WorkspaceService,
};
pub use flm_config::workspace::{WorkspaceRootAccess, WorkspaceRootKind};
pub use ssh_vault::*;

use crate::state::{get_app, run_boundary_async};

/// Mirror of [`WorkspaceRootKind`].
#[flutter_rust_bridge::frb(mirror(WorkspaceRootKind))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _WorkspaceRootKind {
    /// App-local sandbox workspace shared with the agent `file_*` tools.
    SandboxWorkspace,
    /// Folder explicitly granted by the user through a platform folder picker.
    UserGrantedFolder,
    /// Platform external storage (Android app-scoped external dir, SD card, or USB tree).
    ExternalStorage,
}

/// Mirror of [`WorkspaceRootAccess`].
#[flutter_rust_bridge::frb(mirror(WorkspaceRootAccess))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum _WorkspaceRootAccess {
    /// A real filesystem path walked by Rust through `FsSandbox`.
    NativeFs,
    /// An Android SAF `content://` tree URI that only the platform layer can walk.
    PlatformDocumentTree,
}

/// Mirror of [`WorkspaceRoot`].
#[flutter_rust_bridge::frb(mirror(WorkspaceRoot))]
#[derive(Debug, Clone)]
pub struct _WorkspaceRoot {
    /// Stable identifier.
    pub id: String,
    /// Root kind.
    pub kind: WorkspaceRootKind,
    /// How the root is reached.
    pub access: WorkspaceRootAccess,
    /// Human readable label.
    pub display_name: String,
    /// Absolute path or platform document tree URI.
    pub path_or_uri: String,
    /// Effective writability (grant and filesystem permission bits).
    pub writable: bool,
}

/// Mirror of [`WorkspaceEntry`].
#[flutter_rust_bridge::frb(mirror(WorkspaceEntry))]
#[derive(Debug, Clone)]
pub struct _WorkspaceEntry {
    /// File or directory name.
    pub name: String,
    /// Path relative to the root using `/` separators.
    pub rel_path: String,
    /// Whether the entry is a directory.
    pub is_dir: bool,
    /// Size in bytes (`0` for directories).
    pub size_bytes: u64,
    /// Last modification time in Unix milliseconds when the filesystem reports one.
    pub modified_at_ms: Option<u64>,
    /// MIME type inferred from the extension.
    pub mime: String,
}

/// Mirror of [`WorkspaceFileContent`].
#[flutter_rust_bridge::frb(mirror(WorkspaceFileContent))]
#[derive(Debug, Clone)]
pub struct _WorkspaceFileContent {
    /// UTF-8 text payload for textual files.
    pub text: Option<String>,
    /// Base64 payload for binary files.
    pub bytes_base64: Option<String>,
    /// Whether the payload was cut at the byte cap.
    pub truncated: bool,
    /// MIME type inferred from the extension.
    pub mime: String,
}

/// Mirror of [`WorkspaceError`].
#[flutter_rust_bridge::frb(mirror(WorkspaceError))]
#[derive(Debug, Clone)]
pub enum _WorkspaceError {
    /// No root with the given identifier is registered.
    RootNotFound {
        /// Requested root identifier.
        root_id: String,
    },
    /// The root exists in the registry but its location is not currently reachable.
    RootUnavailable {
        /// Root identifier.
        root_id: String,
        /// Registered location.
        location: String,
        /// Detailed reason.
        reason: String,
    },
    /// The root is a platform document tree that only the platform layer can walk.
    RootNotWalkable {
        /// Root identifier.
        root_id: String,
    },
    /// The root grant does not permit writes.
    RootReadOnly {
        /// Root identifier.
        root_id: String,
    },
    /// The relative path escapes the root (traversal or symlink).
    PathEscape {
        /// Root identifier.
        root_id: String,
        /// Offending relative path.
        rel_path: String,
        /// Resolver diagnostic.
        reason: String,
    },
    /// The relative path is malformed (empty, NUL byte, or otherwise unusable).
    InvalidPath {
        /// Offending relative path.
        rel_path: String,
        /// Detailed reason.
        reason: String,
    },
    /// Target does not exist.
    NotFound {
        /// Relative path.
        rel_path: String,
    },
    /// Target is not a directory.
    NotADirectory {
        /// Relative path.
        rel_path: String,
    },
    /// Target is not a regular file.
    NotAFile {
        /// Relative path.
        rel_path: String,
    },
    /// Target already exists.
    AlreadyExists {
        /// Relative path.
        rel_path: String,
    },
    /// Underlying filesystem error.
    Io {
        /// Relative path.
        rel_path: String,
        /// OS error message.
        message: String,
    },
    /// Root registry persistence failure.
    Registry {
        /// Diagnostic details.
        details: String,
    },
    /// A root location rejected at registration time.
    InvalidRoot {
        /// Offending location.
        path_or_uri: String,
        /// Detailed reason.
        reason: String,
    },
    /// Internal runtime failure (uninitialised app, panic, join error).
    Internal {
        /// Diagnostic details.
        details: String,
    },
}

/// Runs a blocking workspace operation against the initialised app inside the panic boundary.
async fn run_workspace<T, F>(op: F) -> Result<T, WorkspaceError>
where
    T: Send + 'static,
    F: FnOnce(WorkspaceService) -> Result<T, WorkspaceError> + Send + 'static,
{
    let outcome = run_boundary_async(|| async move {
        let app = get_app()?;
        // Root the browser at the same directory the agent `file_*` tools operate on
        // (honours `sandbox.app_local_root`) rather than a fixed `store_dir/flm_workspace`.
        let service = WorkspaceService::new(
            app.workdir(),
            flm_config::workspace::WorkspaceRootsConfig::path_in(app.store_dir()),
        );
        let joined = tokio::task::spawn_blocking(move || service.and_then(op)).await;
        Ok(match joined {
            Ok(result) => result,
            Err(join_err) => Err(WorkspaceError::Internal {
                details: format!("workspace task join failure: {join_err}"),
            }),
        })
    })
    .await;
    match outcome {
        Ok(result) => result,
        Err(chat_err) => Err(WorkspaceError::from(chat_err)),
    }
}

/// Lists the browsable roots: the sandbox workspace followed by registered roots.
///
/// # Errors
/// Returns [`WorkspaceError`] when the app is uninitialised or the registry is unreadable.
pub async fn workspace_roots() -> Result<Vec<WorkspaceRoot>, WorkspaceError> {
    run_workspace(|service| service.roots()).await
}

/// Lists a directory inside a root, directories first.
///
/// When listing a root's top level (`rel_path.is_empty()`), retargets the active agent
/// workspace (`FsSandbox`, `ShellTool`, `LspTool`, `WebViewInspectTool`, `Policy`,
/// `TerminalSessionHub`, and `JjWorkspaceEngine`) to that native root if it changed.
///
/// # Errors
/// Returns [`WorkspaceError`] for unknown roots, sandbox escapes, and IO failures.
pub async fn workspace_list_dir(
    root_id: String,
    rel_path: String,
) -> Result<Vec<WorkspaceEntry>, WorkspaceError> {
    if rel_path.trim().is_empty() {
        let root_for_switch = root_id.clone();
        let retarget_outcome = run_boundary_async(|| async move {
            let app = get_app()?;
            let target_native_path = match WorkspaceService::new(
                app.workdir(),
                flm_config::workspace::WorkspaceRootsConfig::path_in(app.store_dir()),
            ) {
                Ok(svc) => match svc.roots() {
                    Ok(roots) => roots
                        .into_iter()
                        .find(|r| {
                            r.id == root_for_switch && r.access == WorkspaceRootAccess::NativeFs
                        })
                        .map(|r| std::path::PathBuf::from(r.path_or_uri)),
                    Err(err) => {
                        tracing::debug!(error = %err, "failed listing roots for workspace retarget");
                        None
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, "failed opening WorkspaceService for retarget");
                    None
                }
            };
            if let Some(target_dir) = target_native_path {
                let current_active = app.active_workspace_dir().await;
                let norm_target = match flm_config::security::canonicalize_clean(&target_dir) {
                    Ok(path) => path,
                    Err(err) => {
                        tracing::debug!(error = %err, path = %target_dir.display(), "canonicalize target workspace dir failed");
                        target_dir
                    }
                };
                let norm_current = match flm_config::security::canonicalize_clean(&current_active) {
                    Ok(path) => path,
                    Err(err) => {
                        tracing::debug!(error = %err, path = %current_active.display(), "canonicalize current workspace dir failed");
                        current_active
                    }
                };
                if norm_target != norm_current
                    && let Err(err) = app.set_active_workspace_root(&root_for_switch).await
                {
                    tracing::warn!(
                        root_id = %root_for_switch,
                        error = %err,
                        "failed retargeting active workspace root during workspace_list_dir"
                    );
                }
            }
            Ok(())
        })
        .await;
        if let Err(err) = retarget_outcome {
            tracing::debug!(error = %err, "skipped workspace root retargeting before list_dir");
        }
    }
    run_workspace(move |service| service.list_dir(&root_id, &rel_path)).await
}

/// Reads a file inside a root, capped at `max_bytes`.
///
/// # Errors
/// Returns [`WorkspaceError`] for unknown roots, sandbox escapes, and IO failures.
pub async fn workspace_read_file(
    root_id: String,
    rel_path: String,
    max_bytes: Option<u64>,
) -> Result<WorkspaceFileContent, WorkspaceError> {
    run_workspace(move |service| service.read_file(&root_id, &rel_path, max_bytes)).await
}

/// Creates or replaces a text file inside a writable root.
///
/// # Errors
/// Returns [`WorkspaceError`] for read-only roots, sandbox escapes, and IO failures.
pub async fn workspace_write_file(
    root_id: String,
    rel_path: String,
    text: String,
) -> Result<WorkspaceEntry, WorkspaceError> {
    run_workspace(move |service| service.write_file(&root_id, &rel_path, &text)).await
}

/// Deletes a file or directory tree inside a writable root.
///
/// # Errors
/// Returns [`WorkspaceError`] for read-only roots, sandbox escapes, and IO failures.
pub async fn workspace_delete(root_id: String, rel_path: String) -> Result<(), WorkspaceError> {
    run_workspace(move |service| service.delete(&root_id, &rel_path)).await
}

/// Creates a directory inside a writable root.
///
/// # Errors
/// Returns [`WorkspaceError`] for read-only roots, existing targets, and IO failures.
pub async fn workspace_mkdir(
    root_id: String,
    rel_path: String,
) -> Result<WorkspaceEntry, WorkspaceError> {
    run_workspace(move |service| service.mkdir(&root_id, &rel_path)).await
}

/// Registers a user-granted folder or external storage location and persists it.
///
/// `writable` is the grant reported by the platform picker (SAF flags, security-scoped
/// bookmark mode); Rust additionally checks filesystem permission bits for native paths.
///
/// # Errors
/// Returns [`WorkspaceError::InvalidRoot`] for unusable locations.
pub async fn workspace_register_root(
    kind: WorkspaceRootKind,
    path_or_uri: String,
    display_name: String,
    writable: bool,
) -> Result<WorkspaceRoot, WorkspaceError> {
    run_workspace(move |service| service.register_root(kind, &path_or_uri, &display_name, writable))
        .await
}

/// Removes a registered root from the persisted registry.
///
/// # Errors
/// Returns [`WorkspaceError::RootNotFound`] for unknown or implicit roots.
pub async fn workspace_unregister_root(root_id: String) -> Result<(), WorkspaceError> {
    run_workspace(move |service| service.unregister_root(&root_id)).await
}

/// Computes a JSON-serialized [`flm_chat::StorageBreakdownReport`] attributing disk space across
/// workspace files, trajectories, media attachments, databases, and cached models.
///
/// # Errors
/// Returns an error string if the app is uninitialised or `filter_json` is malformed.
pub async fn inspect_app_storage_json(filter_json: String) -> Result<String, String> {
    let outcome = run_boundary_async(|| async move {
        let app = get_app()?;
        let filter: flm_chat::StorageQueryFilter = if filter_json.trim().is_empty() {
            flm_chat::StorageQueryFilter::default()
        } else {
            serde_json::from_str(&filter_json).map_err(|err| flm_chat::ChatError::Internal {
                details: format!("Invalid StorageQueryFilter JSON: {err}"),
            })?
        };
        let report = app.inspect_storage_breakdown(&filter).await?;
        serde_json::to_string(&report).map_err(|err| flm_chat::ChatError::Internal {
            details: format!("Failed to serialize StorageBreakdownReport: {err}"),
        })
    })
    .await;
    outcome.map_err(|err| err.to_string())
}

/// Measures the exact multimodal `PromptPlan` placeholder-span token count for a staged attachment
/// before submission (`L114.A.3`, `docs/design/context_and_sampling.md` §25.3).
///
/// # Errors
/// Returns [`WorkspaceError::InvalidPath`] if the dimensions or modality are invalid.
pub fn measure_attachment_tokens(
    mime_type: String,
    width: u32,
    height: u32,
    frames: u32,
) -> Result<u32, WorkspaceError> {
    let lower_mime = mime_type.to_ascii_lowercase();
    let (processor_kind, media_kind) = if lower_mime.starts_with(flm_chat::types::MIME_PREFIX_AUDIO)
    {
        (
            flm_chat::processor::MediaProcessorKind::WhisperAudio,
            flm_chat::MediaKind::Audio,
        )
    } else if lower_mime.starts_with(flm_chat::types::MIME_PREFIX_VIDEO) {
        (
            flm_chat::processor::MediaProcessorKind::Qwen25Vl,
            flm_chat::MediaKind::Video,
        )
    } else {
        (
            flm_chat::processor::MediaProcessorKind::Qwen25Vl,
            flm_chat::MediaKind::Image,
        )
    };
    let measured = flm_chat::types::measure_attachment_tokens(
        processor_kind,
        media_kind,
        width,
        height,
        frames,
    )
    .map_err(|err| WorkspaceError::InvalidPath {
        rel_path: mime_type,
        reason: err.to_string(),
    })?;
    Ok(measured.get())
}

/// Compute context-aware `Tab` completions in Rust for the active terminal session or engine (`L116.C.1`).
#[must_use]
pub fn terminal_complete_input(
    engine_id: String,
    line: String,
    cursor_byte_pos: usize,
) -> Vec<String> {
    let out = crate::api::terminal::complete_terminal_input_ffi(&engine_id, &line, cursor_byte_pos);
    drop(engine_id);
    drop(line);
    out
}
