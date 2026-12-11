//! Contained workspace filesystem and sandboxed Python script endpoints (`SEC-17`, `L113.D.3`, `L128.A.1`).
//!
//! Enforces strict workspace containment, unconditional symlink rejection across every path
//! component, `O_NOFOLLOW` file open/write on Unix, protected-file denylists (`.env*`,
//! `secrets.toml`, `agent.local.toml`, `.git/**`, `.jj/**`, SSH/TLS keys), and `allow_mcp`
//! API-key scope checks before workspace or Python script execution.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Component, Path, PathBuf},
    sync::Arc,
};

use axum::{Extension, extract::State, response::Json};
use http::StatusCode;
use serde::{Deserialize, Serialize};

use crate::{api::flm_slash, auth_keys::AuthenticatedClient, error::ApiError, state::AppState};

const ENV_FLM_WORKSPACE_ROOT: &str = "FLM_WORKSPACE_ROOT";
const MAX_WORKSPACE_READ_BYTES: u64 = 16 * 1024 * 1024;
const PROTECTED_AGENT_TOML: &str = "agent.toml";
const PROTECTED_AGENT_LOCAL_TOML: &str = "agent.local.toml";
const PROTECTED_MCP_JSON: &str = "mcp.json";
const PROTECTED_SECRETS_TOML: &str = "secrets.toml";
const PROTECTED_AUTHORIZED_KEYS: &str = "authorized_keys";
const PROTECTED_KNOWN_HOSTS: &str = "known_hosts";
const PROTECTED_FLMSTATE_EXT: &str = "flmstate";
const PROTECTED_PEM_EXT: &str = "pem";
const PROTECTED_KEY_EXT: &str = "key";
const PROTECTED_P12_EXT: &str = "p12";
const PROTECTED_PFX_EXT: &str = "pfx";
const PROTECTED_ENV_NAME: &str = ".env";
const PROTECTED_ENV_PREFIX: &str = ".env.";
const PROTECTED_GIT_DIR: &str = ".git";
const PROTECTED_JJ_DIR: &str = ".jj";
const PROTECTED_FLM_DIR: &str = ".flm";
const PROTECTED_FERRISLM_DIR: &str = ".ferrislm";
const PROTECTED_SSH_DIR: &str = ".ssh";
const PROTECTED_GNUPG_DIR: &str = ".gnupg";
const PROTECTED_AWS_DIR: &str = ".aws";

/// Request payload for `/v1/flm/workspace/*` path operations (`L113.D.3`).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct WorkspacePathRequest {
    /// Relative path inside the workspace root.
    #[serde(default)]
    pub path: String,
    /// Optional UTF-8 file content for `workspace_write_file`.
    #[serde(default)]
    pub content: Option<String>,
}

/// Request payload for `POST /v1/flm/scripts/run` (`L113.D.3`).
#[derive(Debug, Clone, Deserialize)]
pub struct RunScriptRequest {
    /// Embedded Python source code to execute.
    pub code: String,
}

#[derive(Debug, Serialize)]
struct PythonCodeToolArgs<'a> {
    code: &'a str,
}

/// Response payload for `POST /v1/flm/scripts/run` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunScriptResponse {
    /// Captured standard output from script execution.
    #[serde(default)]
    pub stdout: String,
    /// Captured standard error from script execution.
    #[serde(default)]
    pub stderr: String,
    /// Final return value serialized as JSON.
    #[serde(default)]
    pub result: Option<serde_json::Value>,
    /// Additional tool metadata fields preserved transparently.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Response payload for `GET /v1/flm/workspace/roots` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceRootsResponse {
    /// Configured workspace root paths.
    pub roots: Vec<String>,
}

/// Directory entry returned by `POST /v1/flm/workspace/list_dir` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceDirEntryDto {
    /// Entry filename.
    pub name: String,
    /// `true` if this entry is a directory.
    pub is_dir: bool,
    /// File size in bytes (`0` for directories).
    pub size_bytes: u64,
}

/// Response payload for `POST /v1/flm/workspace/list_dir` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceListDirResponse {
    /// Listed directory entries.
    pub entries: Vec<WorkspaceListDirEntryAlias>,
}

type WorkspaceListDirEntryAlias = WorkspaceDirEntryDto;

/// Response payload for `POST /v1/flm/workspace/read_file` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceReadFileResponse {
    /// Requested workspace-relative path.
    pub path: String,
    /// UTF-8 file contents.
    pub content: String,
}

/// Response payload for `POST /v1/flm/workspace/write_file` (`L113.D.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceWriteFileResponse {
    /// Requested workspace-relative path.
    pub path: String,
    /// Number of bytes written.
    pub bytes_written: usize,
}

pub(crate) fn env_workspace_root() -> Option<PathBuf> {
    let env_root = std::env::var_os(ENV_FLM_WORKSPACE_ROOT)?;
    let pb = PathBuf::from(env_root);
    (!pb.as_os_str().is_empty()).then_some(pb)
}

/// Resolve the active configured workspace root from [`AppState::config`] or `FLM_WORKSPACE_ROOT`.
#[must_use]
pub fn effective_workspace_root(state: &AppState) -> Option<PathBuf> {
    if let Some(ref configured) = state.config.workspace_root
        && !configured.as_os_str().is_empty()
    {
        return Some(configured.clone());
    }
    env_workspace_root()
}

/// Return `true` when the caller's authenticated [`crate::auth_keys::NamedApiKey`] permits MCP / workspace / script operations.
#[must_use]
pub fn client_allows_mcp_or_scripts(
    state: &AppState,
    client: Option<&AuthenticatedClient>,
) -> bool {
    let Some(authed) = client else {
        return true;
    };
    let ring = match state.key_ring() {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(error = %err, "Failed reading key_ring during allow_mcp check; denying");
            return false;
        }
    };
    ring.find_by_client(authed)
        .is_none_or(|named| named.quota.allow_mcp)
}

fn require_authorized_workspace_root(
    state: &AppState,
    client: Option<&AuthenticatedClient>,
) -> Result<PathBuf, ApiError> {
    if !client_allows_mcp_or_scripts(state, client) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids workspace and script operations",
        ));
    }
    effective_workspace_root(state).ok_or_else(|| {
        ApiError::forbidden(
            "workspace API requires an explicitly configured workspace_root or FLM_WORKSPACE_ROOT directory",
        )
    })
}

fn is_protected_component_name(comp_lower: &str) -> bool {
    matches!(
        comp_lower,
        PROTECTED_GIT_DIR
            | PROTECTED_JJ_DIR
            | PROTECTED_FLM_DIR
            | PROTECTED_FERRISLM_DIR
            | PROTECTED_SSH_DIR
            | PROTECTED_GNUPG_DIR
            | PROTECTED_AWS_DIR
    )
}

fn is_protected_file_name(name_lower: &str) -> bool {
    if name_lower == PROTECTED_ENV_NAME
        || name_lower.starts_with(PROTECTED_ENV_PREFIX)
        || name_lower == PROTECTED_AGENT_TOML
        || name_lower == PROTECTED_AGENT_LOCAL_TOML
        || name_lower.ends_with(".local.toml")
        || name_lower == PROTECTED_MCP_JSON
        || name_lower == PROTECTED_SECRETS_TOML
        || name_lower == PROTECTED_AUTHORIZED_KEYS
        || name_lower == PROTECTED_KNOWN_HOSTS
        || name_lower.starts_with("id_rsa")
        || name_lower.starts_with("id_ed25519")
        || name_lower.starts_with("id_ecdsa")
    {
        return true;
    }
    Path::new(name_lower).extension().is_some_and(|ext| {
        matches!(
            ext.to_string_lossy().as_ref(),
            PROTECTED_PEM_EXT
                | PROTECTED_KEY_EXT
                | PROTECTED_P12_EXT
                | PROTECTED_PFX_EXT
                | PROTECTED_FLMSTATE_EXT
        )
    })
}

fn is_protected_workspace_target(canonical_root: &Path, resolved_path: &Path) -> bool {
    let rel = resolved_path
        .strip_prefix(canonical_root)
        .unwrap_or(resolved_path);
    for comp in rel.components() {
        if let Component::Normal(os_str) = comp {
            let lower = os_str.to_string_lossy().to_ascii_lowercase();
            if is_protected_component_name(&lower) || is_protected_file_name(&lower) {
                return true;
            }
        }
    }
    let mut policy = flm_agent::Policy::default_desktop();
    policy.set_active_workspace(Some(canonical_root.to_path_buf()));
    policy.is_path_hard_denied(resolved_path)
}

/// Resolve `rel_path` strictly within `root` (`SEC-17`, `L128.A.1`).
///
/// Rejects `..` (`ParentDir`) traversal, absolute paths outside `root`, protected secret/VCS
/// paths, and symlinks at any path component.
///
/// # Errors
/// Returns [`StatusCode::FORBIDDEN`] (`403`) when the path attempts traversal, hits a protected
/// file/directory, or traverses a symlink, or [`StatusCode::BAD_REQUEST`] (`400`) when invalid.
pub fn resolve_contained_workspace_path(
    root: &Path,
    rel_path: &str,
) -> Result<PathBuf, StatusCode> {
    if rel_path.contains('\0') {
        return Err(StatusCode::BAD_REQUEST);
    }
    let rel_lower = rel_path.to_ascii_lowercase();
    if rel_path.contains('\\')
        || rel_lower.contains("%2e")
        || rel_lower.contains("%2f")
        || rel_lower.contains("%5c")
    {
        return Err(StatusCode::FORBIDDEN);
    }

    let root_sym = std::fs::symlink_metadata(root).map_err(|err| {
        tracing::debug!(root = %root.display(), error = %err, "Workspace root metadata unavailable");
        StatusCode::BAD_REQUEST
    })?;
    if root_sym.file_type().is_symlink() {
        return Err(StatusCode::FORBIDDEN);
    }

    let canonical_root = std::fs::canonicalize(root).map_err(|err| {
        tracing::debug!(root = %root.display(), error = %err, "Failed canonicalizing workspace root");
        StatusCode::BAD_REQUEST
    })?;

    let trimmed = rel_path.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(canonical_root);
    }

    let candidate_rel = Path::new(trimmed);
    for comp in candidate_rel.components() {
        match comp {
            Component::ParentDir | Component::Prefix(_) => {
                return Err(StatusCode::FORBIDDEN);
            }
            Component::RootDir => {
                if !candidate_rel.starts_with(&canonical_root) && !candidate_rel.starts_with(root) {
                    return Err(StatusCode::FORBIDDEN);
                }
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }

    let rel_tail = if candidate_rel.is_absolute() {
        match candidate_rel.strip_prefix(&canonical_root) {
            Ok(stripped) => stripped.to_path_buf(),
            Err(_canon_err) => match candidate_rel.strip_prefix(root) {
                Ok(stripped) => stripped.to_path_buf(),
                Err(err) => {
                    tracing::debug!(path = %candidate_rel.display(), error = %err, "Absolute workspace path outside root");
                    return Err(StatusCode::FORBIDDEN);
                }
            },
        }
    } else {
        candidate_rel.to_path_buf()
    };

    let mut cur = canonical_root.clone();
    for comp in rel_tail.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let lower = seg.to_string_lossy().to_ascii_lowercase();
                if is_protected_component_name(&lower) || is_protected_file_name(&lower) {
                    return Err(StatusCode::FORBIDDEN);
                }
                cur.push(seg);
                match std::fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(StatusCode::FORBIDDEN);
                        }
                        let canon_step = std::fs::canonicalize(&cur).map_err(|err| {
                            tracing::debug!(path = %cur.display(), error = %err, "Failed canonicalizing workspace component");
                            StatusCode::FORBIDDEN
                        })?;
                        if !canon_step.starts_with(&canonical_root) {
                            return Err(StatusCode::FORBIDDEN);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => {
                        tracing::debug!(path = %cur.display(), error = %err, "Workspace path component metadata error");
                        return Err(StatusCode::FORBIDDEN);
                    }
                }
            }
            Component::ParentDir | Component::Prefix(_) | Component::RootDir => {
                return Err(StatusCode::FORBIDDEN);
            }
        }
    }

    if !cur.starts_with(&canonical_root) || is_protected_workspace_target(&canonical_root, &cur) {
        return Err(StatusCode::FORBIDDEN);
    }

    Ok(cur)
}

fn map_workspace_path_status(status: StatusCode) -> ApiError {
    if status == StatusCode::FORBIDDEN {
        ApiError::forbidden(
            "workspace path escapes active workspace root, traverses a symlink, or targets a protected file",
        )
    } else {
        ApiError::bad_request("invalid workspace path")
    }
}

fn read_file_no_follow(path: &Path) -> std::io::Result<String> {
    use std::io::Read as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if meta.len() > MAX_WORKSPACE_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("workspace file exceeds {MAX_WORKSPACE_READ_BYTES} byte read limit"),
        ));
    }
    let mut raw_bytes = Vec::new();
    file.take(MAX_WORKSPACE_READ_BYTES + 1)
        .read_to_end(&mut raw_bytes)?;
    if raw_bytes.len() as u64 > MAX_WORKSPACE_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("workspace file exceeds {MAX_WORKSPACE_READ_BYTES} byte read limit"),
        ));
    }
    String::from_utf8(raw_bytes)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))
}

fn write_file_no_follow(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

/// Handle `GET /v1/flm/workspace/roots` (`L113.D.3`).
///
/// # Errors
/// Returns [`ApiError::Forbidden`] if the caller's API key disallows workspace/MCP access.
pub async fn handle_workspace_roots(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
) -> Result<Json<WorkspaceRootsResponse>, ApiError> {
    let client_ref = client.as_ref().map(|Extension(c)| c);
    if !client_allows_mcp_or_scripts(&state, client_ref) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids workspace inspection",
        ));
    }
    let roots: Vec<String> = effective_workspace_root(&state)
        .into_iter()
        .map(|r| r.to_string_lossy().into_owned())
        .collect();
    Ok(Json(WorkspaceRootsResponse { roots }))
}

/// Handle `POST /v1/flm/workspace/list_dir` (`L113.D.3`, `L128.A.1`).
///
/// # Errors
/// Returns [`ApiError`] if the path escapes the workspace root or directory cannot be read.
pub async fn handle_workspace_list_dir(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<WorkspacePathRequest>,
) -> Result<Json<WorkspaceListDirResponse>, ApiError> {
    let client_ref = client.as_ref().map(|Extension(c)| c);
    let root = require_authorized_workspace_root(&state, client_ref)?;
    let target =
        resolve_contained_workspace_path(&root, &req.path).map_err(map_workspace_path_status)?;
    let rd = std::fs::read_dir(&target)
        .map_err(|err| ApiError::bad_request(format!("workspace_list_dir failed: {err}")))?;
    let mut entries = Vec::new();
    for entry_res in rd {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Skipping unreadable directory entry in workspace_list_dir");
                continue;
            }
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let lower = name.to_ascii_lowercase();
        if is_protected_component_name(&lower) || is_protected_file_name(&lower) {
            continue;
        }
        let (is_dir, size_bytes) = match std::fs::symlink_metadata(entry.path()) {
            Ok(meta) if meta.file_type().is_symlink() => continue,
            Ok(meta) => (meta.is_dir(), meta.len()),
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read workspace directory entry metadata");
                continue;
            }
        };
        entries.push(WorkspaceDirEntryDto {
            name,
            is_dir,
            size_bytes,
        });
    }
    Ok(Json(WorkspaceListDirResponse { entries }))
}

/// Handle `POST /v1/flm/workspace/read_file` (`L113.D.3`, `L128.A.1`).
///
/// # Errors
/// Returns [`ApiError`] if the path escapes the workspace root, targets a protected file, or cannot be read.
pub async fn handle_workspace_read_file(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<WorkspacePathRequest>,
) -> Result<Json<WorkspaceReadFileResponse>, ApiError> {
    let client_ref = client.as_ref().map(|Extension(c)| c);
    let root = require_authorized_workspace_root(&state, client_ref)?;
    if req.path.trim().is_empty() {
        return Err(ApiError::bad_request(
            "workspace_read_file requires non-empty `path`",
        ));
    }
    let target =
        resolve_contained_workspace_path(&root, &req.path).map_err(map_workspace_path_status)?;
    let content = read_file_no_follow(&target)
        .map_err(|err| ApiError::bad_request(format!("workspace_read_file failed: {err}")))?;
    Ok(Json(WorkspaceReadFileResponse {
        path: req.path,
        content,
    }))
}

/// Handle `POST /v1/flm/workspace/write_file` (`L113.D.3`, `L128.A.1`).
///
/// # Errors
/// Returns [`ApiError`] if `content` is `None`, the path escapes the workspace root or targets
/// a protected file, or the file cannot be written.
pub async fn handle_workspace_write_file(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<WorkspacePathRequest>,
) -> Result<Json<WorkspaceWriteFileResponse>, ApiError> {
    let Some(body) = req.content else {
        return Err(ApiError::bad_request(
            "workspace_write_file requires non-null `content` field",
        ));
    };
    if req.path.trim().is_empty() {
        return Err(ApiError::bad_request(
            "workspace_write_file requires non-empty `path`",
        ));
    }
    let client_ref = client.as_ref().map(|Extension(c)| c);
    let root = require_authorized_workspace_root(&state, client_ref)?;
    let target =
        resolve_contained_workspace_path(&root, &req.path).map_err(map_workspace_path_status)?;
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|err| {
            ApiError::bad_request(format!("workspace_write_file create_dir_all failed: {err}"))
        })?;
    }
    let rechecked =
        resolve_contained_workspace_path(&root, &req.path).map_err(map_workspace_path_status)?;
    write_file_no_follow(&rechecked, body.as_bytes())
        .map_err(|err| ApiError::bad_request(format!("workspace_write_file failed: {err}")))?;
    Ok(Json(WorkspaceWriteFileResponse {
        path: req.path,
        bytes_written: body.len(),
    }))
}

pub use handle_workspace_list_dir as workspace_list_dir;
pub use handle_workspace_read_file as workspace_read_file;
pub use handle_workspace_write_file as workspace_write_file;

/// Handle `POST /v1/flm/scripts/run` (`L113.D.3`, `SEC-17`).
///
/// Requires `allow_mcp == true` on authenticated [`crate::auth_keys::NamedApiKey`]s and an explicitly configured
/// `workspace_root` (or attached [`flm_chat::ChatApp`] store directory) — never falls back to
/// host CWD or unconfigured `/tmp` execution.
///
/// # Errors
/// Returns [`ApiError`] if caller authorization, workspace configuration, sandbox initialization,
/// or script execution fails.
pub async fn handle_run_script(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<RunScriptRequest>,
) -> Result<Json<RunScriptResponse>, ApiError> {
    use flm_agent::Tool;

    let client_ref = client.as_ref().map(|Extension(c)| c);
    if !client_allows_mcp_or_scripts(&state, client_ref) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids script execution on POST /v1/flm/scripts/run",
        ));
    }

    let Some(root) = effective_workspace_root(&state) else {
        return Err(ApiError::forbidden(
            "POST /v1/flm/scripts/run requires an explicitly configured workspace_root",
        ));
    };

    let est_prompt_tokens = req.code.len().div_ceil(4).max(1);
    let (_max_tokens, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client_ref,
        None,
        est_prompt_tokens,
        state.config.default_max_tokens,
    )?;

    let sandbox = flm_agent::tools::FsSandbox::new(&root).map_err(|err| {
        ApiError::internal(
            format!("failed to initialize sandbox: {err}"),
            "sandbox_error",
        )
    })?;
    let mut policy = flm_agent::Policy::default_desktop();
    policy.set_active_workspace(Some(root));
    policy.auto_approve.insert(flm_agent::Permission::Pure);
    policy.auto_approve.insert(flm_agent::Permission::ReadLocal);
    policy
        .auto_approve
        .insert(flm_agent::Permission::WriteLocal);
    let agent_backend = flm_slash::resolve_script_agent_backend(&state);
    let py_tool = flm_agent::tools::PythonTool::new()
        .with_policy(policy)
        .with_sandbox(&sandbox)
        .with_inference_backend(agent_backend);
    let args = serde_json::to_value(PythonCodeToolArgs { code: &req.code }).map_err(|err| {
        ApiError::internal(
            format!("failed encoding python tool args: {err}"),
            "serialization_error",
        )
    })?;
    let val = py_tool
        .execute(&args)
        .await
        .map_err(|err| ApiError::bad_request(format!("run_script execution failed: {err}")))?;
    if let Some(ref mut reservation) = budget_reservation {
        let committed = reservation.commit_actual(est_prompt_tokens as u64);
        tracing::trace!(
            requests_last_minute = committed.requests_last_minute,
            "committed POST /v1/flm/scripts/run quota usage"
        );
    }
    let typed: RunScriptResponse = serde_json::from_value(val).map_err(|err| {
        ApiError::internal(
            format!("failed decoding python tool response: {err}"),
            "serialization_error",
        )
    })?;
    Ok(Json(typed))
}
