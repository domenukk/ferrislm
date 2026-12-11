#![forbid(unsafe_code)]
//! Safe portable `.flmstate` configuration, `/goal` summary, and nested `BoxVfs` workspace
//! export/import helpers (`Wave R3`, `Wave R3-B`).

mod import_guard;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
};

use flm_agent::goal_persistence::{
    DurableGoalLedger, GoalJudgeVerdict as LedgerGoalVerdict, PersistedGoalRecord,
};
use flm_box::{BoxVfs, InMemoryBoxVfs, VfsNodeKind};
use flm_config::{FlmConfig, McpTransportConfig, ModelTiersConfig, model_tiers::RemoteApiKeyRef};

pub(super) use self::import_guard::{
    apply_imported_portable_config, disarm_imported_scheduled_scripts,
    is_dangerous_mcp_stdio_env_key, validate_and_sanitize_imported_config,
};
use super::StateImportPolicy;
use crate::{
    app::ChatApp,
    error::ChatError,
    goal_loop::{ActiveGoalState, GoalJudgeVerdict, GoalStatus, GoalVerdictStatus},
    types::ConversationId,
};

/// Maximum byte size (`4 MiB`) permitted for a single exported/imported `BoxVfs` workspace file.
pub const MAX_EXPORTED_BOX_VFS_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum cumulative byte size (`32 MiB`) permitted across all `box_vfs_files` in a `.flmstate` bundle.
pub const MAX_EXPORTED_BOX_VFS_TOTAL_BYTES: usize = 32 * 1024 * 1024;

/// Maximum file count (`2,048`) permitted in `box_vfs_files`.
pub const MAX_EXPORTED_BOX_VFS_FILES: usize = 2_048;

const MAX_VFS_EXPORT_DEPTH: usize = 16;
const GOAL_LEDGER_FILE_NAME: &str = "goal_ledger.json";
const WORKSPACE_FILES_DIR_NAME: &str = "workspace_files";
const SKIPPED_WORKSPACE_EXPORT_DIRS: &[&str] = &[".git", ".jj", "node_modules", "target"];
const STATUS_PREFIX_PAUSED: &str = "paused:";
const STATUS_PREFIX_HALTED: &str = "halted:";

fn canonical_or_raw(path: &Path) -> PathBuf {
    match std::fs::canonicalize(path) {
        Ok(canon) => canon,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "canonicalize fallback to raw path");
            path.to_path_buf()
        }
    }
}

fn is_distinct_workspace_dir(candidate: &Path, store_dir: &Path) -> bool {
    !candidate.as_os_str().is_empty() && canonical_or_raw(candidate) != canonical_or_raw(store_dir)
}

fn is_strict_subpath_of(candidate: &Path, parent: &Path) -> bool {
    let cand = canonical_or_raw(candidate);
    let root = canonical_or_raw(parent);
    cand != root && cand.starts_with(&root)
}

fn clean_disk_rel_path(base_dir: &Path, path: &Path) -> Option<String> {
    let rel = match path.strip_prefix(base_dir) {
        Ok(rel) => rel,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "path outside base_dir");
            return None;
        }
    };
    let mut segs = Vec::new();
    for comp in rel.components() {
        if let Component::Normal(os_seg) = comp
            && let Some(s) = os_seg.to_str()
        {
            segs.push(s);
        } else {
            return None;
        }
    }
    if segs.is_empty() {
        return None;
    }
    match validate_clean_box_vfs_relative_path(&segs.join("/")) {
        Ok(clean) => Some(clean),
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "skipping invalid relative workspace path");
            None
        }
    }
}

pub(super) fn is_secret_workspace_rel_path(rel_path: &str) -> bool {
    let trimmed = rel_path.trim();
    let lower = trimmed.to_ascii_lowercase();
    let base = lower.rsplit(['/', '\\']).next().unwrap_or(lower.as_str());
    let has_secret_ext = Path::new(base)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pem") || ext.eq_ignore_ascii_case("key"));
    base == ".env"
        || base.starts_with(".env.")
        || base == "secrets.toml"
        || base == "agent.local.toml"
        || base == "keystore_vault.enc"
        || base.ends_with(".enc.key")
        || has_secret_ext
        || base == "id_ed25519"
        || base == "id_rsa"
}

pub(super) fn is_secret_env_key_name(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    upper.contains("KEY")
        || upper.contains("TOKEN")
        || upper.contains("SECRET")
        || upper.contains("PASSWORD")
        || upper.contains("PASSWD")
        || upper.contains("CREDENTIAL")
        || upper.contains("AUTH")
}

fn is_secret_ext_key_name(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    for word in lower.split(['.', '_']) {
        if matches!(
            word,
            "secret"
                | "secrets"
                | "token"
                | "tokens"
                | "password"
                | "passwd"
                | "credential"
                | "credentials"
                | "bearer"
                | "apikey"
                | "auth"
                | "private"
        ) {
            return true;
        }
    }
    lower.ends_with("_key")
        || Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("key"))
}

fn looks_like_secret_token_value(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("bearer ")
        || lower.starts_with("basic ")
        || lower.starts_with("authorization:")
        || lower.starts_with("sk-")
        || lower.starts_with("flm_peer_")
        || lower.starts_with("flm_sk_")
        || lower.starts_with("ghp_")
        || lower.starts_with("gho_")
        || lower.starts_with("github_pat_")
        || lower.starts_with("xoxb-")
        || lower.starts_with("xapp-")
        || lower.starts_with("aiza")
        || lower.starts_with("glpat-")
        || lower.contains("token=")
        || lower.contains("api_key=")
    {
        return true;
    }
    trimmed.starts_with("eyJ") && trimmed.split('.').count() == 3
}

fn is_secret_ext_entry<V: serde::Serialize>(key: &str, value: &V) -> bool {
    if is_secret_ext_key_name(key) {
        return true;
    }
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => looks_like_secret_token_value(&s),
        Ok(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(serde_json::Value::as_str)
            .any(looks_like_secret_token_value),
        _ => false,
    }
}

/// Resolves the live configuration snapshot for export, merging live `ConfigService` updates with
/// any in-memory `ChatConfig.agent_config` overrides.
pub(super) fn resolve_live_export_config(app: &ChatApp) -> FlmConfig {
    let fallback = &app.inner.config.agent_config;
    let Ok(snap) = app.config_service().snapshot() else {
        return fallback.clone();
    };
    let default_cfg = FlmConfig::default();
    let mut cfg = snap.config;
    if cfg.execution == default_cfg.execution && fallback.execution != default_cfg.execution {
        cfg.execution.clone_from(&fallback.execution);
    }
    if cfg.server == default_cfg.server && fallback.server != default_cfg.server {
        cfg.server.clone_from(&fallback.server);
    }
    if cfg.hub == default_cfg.hub && fallback.hub != default_cfg.hub {
        cfg.hub.clone_from(&fallback.hub);
    }
    if cfg.channels == default_cfg.channels && fallback.channels != default_cfg.channels {
        cfg.channels.clone_from(&fallback.channels);
    }
    if cfg.webhooks.is_empty() && !fallback.webhooks.is_empty() {
        cfg.webhooks.clone_from(&fallback.webhooks);
    }
    if cfg.ext.is_empty() && !fallback.ext.is_empty() {
        cfg.ext.clone_from(&fallback.ext);
    }
    if cfg.backends.remote.is_empty() && !fallback.backends.remote.is_empty() {
        cfg.backends.remote.clone_from(&fallback.backends.remote);
    }
    if cfg.model_tiers == ModelTiersConfig::default()
        && fallback.model_tiers != ModelTiersConfig::default()
    {
        cfg.model_tiers.clone_from(&fallback.model_tiers);
    }
    if cfg.mcp == default_cfg.mcp && fallback.mcp != default_cfg.mcp {
        cfg.mcp.clone_from(&fallback.mcp);
    } else if cfg.mcp.servers.is_empty() && !fallback.mcp.servers.is_empty() {
        cfg.mcp.servers.clone_from(&fallback.mcp.servers);
    }
    if cfg.placement.peers.is_empty() && !fallback.placement.peers.is_empty() {
        cfg.placement.peers.clone_from(&fallback.placement.peers);
    }
    cfg
}

/// Scrubs all raw plaintext secrets and dangerous loader/interpreter env vars from `config`
/// while preserving `api_key_ref` (`env:...` / `vault:...`), `model_tiers` metadata, `mcp`, and `placement.peers`.
pub(super) fn scrub_export_config_secrets(config: &mut FlmConfig, include_secrets: bool) {
    if !include_secrets {
        for remote_model in &mut config.model_tiers.remote_models {
            if let Some(raw_key) = remote_model.api_key.take() {
                let trimmed = raw_key.trim();
                if !trimmed.is_empty()
                    && let Ok(parsed_ref) = trimmed.parse::<RemoteApiKeyRef>()
                    && remote_model.api_key_ref.is_none()
                {
                    remote_model.api_key_ref = Some(parsed_ref);
                }
            }
        }
        for remote in &mut config.backends.remote {
            remote.api_key = None;
            remote.api_key_ref = None;
        }
        config.server.api_key = None;
        config.server.tokens.clear();
        config.server.api_key_ref = None;
        config.hub = flm_config::hub::HubConfig {
            max_parallel_files: config.hub.max_parallel_files,
            ..flm_config::hub::HubConfig::default()
        };
        config.mcp.server_auth_token = None;
    }
    for srv in config.mcp.servers.values_mut() {
        match &mut srv.transport {
            McpTransportConfig::Http { auth_token, .. } => {
                if !include_secrets {
                    let keep_ref = auth_token.as_deref().is_some_and(|raw| {
                        match raw.trim().parse::<flm_config::SecretRef>() {
                            Ok(_parsed) => true,
                            Err(_not_secret_ref) => false,
                        }
                    });
                    if !keep_ref {
                        *auth_token = None;
                    }
                }
            }
            McpTransportConfig::Stdio { env, .. } => {
                env.retain(|k, _v| {
                    !is_dangerous_mcp_stdio_env_key(k)
                        && (include_secrets || !is_secret_env_key_name(k))
                });
            }
        }
    }
    if !include_secrets {
        config.channels.telegram.bot_token_secret.clear();
        config.channels.slack.bot_token_secret.clear();
        config.channels.slack.app_token_secret.clear();
        config.channels.slack.signing_secret = None;
        config.channels.discord.bot_token_secret.clear();
        config.channels.webhook_chat.secret_key_name.clear();
        config.webhooks.clear();
        let keys_to_scrub: Vec<flm_config::ext::ExtKeyName> = config
            .ext
            .iter()
            .filter(|(k, v)| is_secret_ext_entry(k.as_str(), v))
            .map(|(k, _v)| k.clone())
            .collect();
        for ext_key in keys_to_scrub {
            let was_removed = config.ext.remove(&ext_key);
            tracing::trace!(key = %ext_key, was_removed, "scrubbed secret entry from config.ext");
        }
    }
}

/// Validates and normalizes a relative `BoxVfs` workspace file path, strictly rejecting empty paths,
/// leading `/`, Windows drive prefixes (`:`), backslashes (`\`), NUL bytes, `.`, and `..` segments.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if `raw_rel` is not a clean relative path.
pub fn validate_clean_box_vfs_relative_path(raw_rel: &str) -> Result<String, ChatError> {
    if raw_rel.is_empty() || raw_rel.trim().is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "box_vfs_files path must not be empty".to_owned(),
        });
    }
    if raw_rel.contains('\0') {
        return Err(ChatError::InvalidArgument {
            reason: "box_vfs_files path must not contain NUL bytes".to_owned(),
        });
    }
    if raw_rel.contains('\\') {
        return Err(ChatError::InvalidArgument {
            reason: format!("box_vfs_files path `{raw_rel}` must not contain backslashes (`\\`)"),
        });
    }
    if raw_rel.starts_with('/') {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "box_vfs_files path `{raw_rel}` must be relative (leading `/` rejected)"
            ),
        });
    }
    let mut clean_segments = Vec::new();
    for (idx, seg) in raw_rel.split('/').enumerate() {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "box_vfs_files path `{raw_rel}` contains forbidden empty, `.`, or `..` traversal segment"
                ),
            });
        }
        if idx == 0 && seg.contains(':') {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "box_vfs_files path `{raw_rel}` must not contain drive or scheme prefix (`:`)"
                ),
            });
        }
        clean_segments.push(seg);
    }
    let candidate = Path::new(raw_rel);
    if !candidate
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(ChatError::InvalidArgument {
            reason: format!("box_vfs_files path `{raw_rel}` contains non-normal path components"),
        });
    }
    Ok(clean_segments.join("/"))
}

/// Collected workspace files and empty directories for `.flmstate` export.
pub(super) struct CollectedWorkspaceTree {
    pub files: BTreeMap<String, Vec<u8>>,
    pub dirs: Vec<String>,
}

struct WorkspaceExportAccumulator {
    include_secrets: bool,
    total_bytes: usize,
    files: BTreeMap<String, Vec<u8>>,
    dirs: BTreeSet<String>,
}

impl WorkspaceExportAccumulator {
    const fn new(include_secrets: bool) -> Self {
        Self {
            include_secrets,
            total_bytes: 0,
            files: BTreeMap::new(),
            dirs: BTreeSet::new(),
        }
    }
}

fn collect_in_memory_vfs_recursive(
    vfs: &InMemoryBoxVfs,
    root_prefix: &str,
    dir_path: &str,
    depth: usize,
    acc: &mut WorkspaceExportAccumulator,
) -> Result<(), ChatError> {
    if depth > MAX_VFS_EXPORT_DEPTH || acc.files.len() >= MAX_EXPORTED_BOX_VFS_FILES {
        return Ok(());
    }
    let entries = match vfs.list_dir(dir_path) {
        Ok(list) => list,
        Err(_absent) => return Ok(()),
    };
    if entries.is_empty() && depth > 0 && acc.dirs.len() < MAX_EXPORTED_BOX_VFS_FILES {
        let rel_dir = dir_path
            .strip_prefix(root_prefix)
            .unwrap_or(dir_path)
            .trim_start_matches('/');
        match validate_clean_box_vfs_relative_path(rel_dir) {
            Ok(clean_dir) => {
                acc.dirs.insert(clean_dir);
            }
            Err(err) => {
                tracing::debug!(path = %dir_path, error = %err, "skipping invalid empty VFS dir during export");
            }
        }
        return Ok(());
    }
    for entry in entries {
        if acc.files.len() >= MAX_EXPORTED_BOX_VFS_FILES {
            break;
        }
        match entry.kind {
            VfsNodeKind::Directory => {
                collect_in_memory_vfs_recursive(vfs, root_prefix, &entry.path, depth + 1, acc)?;
            }
            VfsNodeKind::File => {
                let rel_candidate = entry
                    .path
                    .strip_prefix(root_prefix)
                    .unwrap_or(entry.path.as_str())
                    .trim_start_matches('/');
                let Ok(clean_rel) = validate_clean_box_vfs_relative_path(rel_candidate) else {
                    continue;
                };
                if acc.files.contains_key(&clean_rel) {
                    continue;
                }
                if !acc.include_secrets && is_secret_workspace_rel_path(&clean_rel) {
                    continue;
                }
                match vfs.read_file(&entry.path) {
                    Ok(bytes)
                        if bytes.len() <= MAX_EXPORTED_BOX_VFS_FILE_BYTES
                            && acc.total_bytes.saturating_add(bytes.len())
                                <= MAX_EXPORTED_BOX_VFS_TOTAL_BYTES =>
                    {
                        acc.total_bytes = acc.total_bytes.saturating_add(bytes.len());
                        acc.files.insert(clean_rel, bytes);
                    }
                    Ok(_oversized) => {}
                    Err(err) => {
                        tracing::debug!(
                            path = %entry.path,
                            error = %err,
                            "skipping unreadable VFS file during state export"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn collect_disk_workspace_files_recursive(
    base_dir: &Path,
    cur_dir: &Path,
    depth: usize,
    acc: &mut WorkspaceExportAccumulator,
) {
    if depth > MAX_VFS_EXPORT_DEPTH || acc.files.len() >= MAX_EXPORTED_BOX_VFS_FILES {
        return;
    }
    let Ok(rd) = std::fs::read_dir(cur_dir) else {
        return;
    };
    let mut saw_child = false;
    for entry_res in rd {
        if acc.files.len() >= MAX_EXPORTED_BOX_VFS_FILES {
            break;
        }
        let Ok(entry) = entry_res else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if let Some(name) = entry.file_name().to_str()
                && SKIPPED_WORKSPACE_EXPORT_DIRS.contains(&name)
            {
                continue;
            }
            saw_child = true;
            collect_disk_workspace_files_recursive(base_dir, &path, depth + 1, acc);
        } else if ft.is_file() {
            saw_child = true;
            let Some(clean_rel) = clean_disk_rel_path(base_dir, &path) else {
                continue;
            };
            if acc.files.contains_key(&clean_rel) {
                continue;
            }
            if !acc.include_secrets && is_secret_workspace_rel_path(&clean_rel) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let Ok(file_len) = usize::try_from(meta.len()) else {
                continue;
            };
            if file_len > MAX_EXPORTED_BOX_VFS_FILE_BYTES
                || acc.total_bytes.saturating_add(file_len) > MAX_EXPORTED_BOX_VFS_TOTAL_BYTES
            {
                continue;
            }
            match std::fs::read(&path) {
                Ok(bytes)
                    if bytes.len() <= MAX_EXPORTED_BOX_VFS_FILE_BYTES
                        && acc.total_bytes.saturating_add(bytes.len())
                            <= MAX_EXPORTED_BOX_VFS_TOTAL_BYTES =>
                {
                    acc.total_bytes = acc.total_bytes.saturating_add(bytes.len());
                    acc.files.insert(clean_rel, bytes);
                }
                Ok(_oversized) => {}
                Err(err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err,
                        "skipping unreadable disk workspace file during state export"
                    );
                }
            }
        }
    }
    if !saw_child
        && depth > 0
        && acc.dirs.len() < MAX_EXPORTED_BOX_VFS_FILES
        && let Some(clean_dir) = clean_disk_rel_path(base_dir, cur_dir)
    {
        acc.dirs.insert(clean_dir);
    }
}

/// Recursively exports nested `app.workdir()`, `BoxVfs` (`InMemoryBoxVfs`), and legacy
/// `<store_dir>/workspace_files` entries plus empty directories using clean forward-slash
/// relative paths (`src/lib.rs`, `notes/plan.md`) with bounded size caps.
///
/// Precedence: `app.workdir()` > in-memory `box_vfs` > legacy `<store_dir>/workspace_files`
/// so edits made through the File Browser or agent file tools always win over stale copies.
pub(super) fn collect_export_box_vfs_files(
    app: &ChatApp,
    store_dir: &Path,
    include_box_vfs_workspace: bool,
    include_secrets: bool,
) -> Result<CollectedWorkspaceTree, ChatError> {
    let mut acc = WorkspaceExportAccumulator::new(include_secrets);
    if !include_box_vfs_workspace {
        return Ok(CollectedWorkspaceTree {
            files: BTreeMap::new(),
            dirs: Vec::new(),
        });
    }

    let workdir = app.workdir();
    if is_distinct_workspace_dir(&workdir, store_dir) && workdir.is_dir() {
        collect_disk_workspace_files_recursive(&workdir, &workdir, 0, &mut acc);
    }

    let vfs = &app.inner.runtime_persistence.box_vfs;
    let root_prefix = vfs.root_path().trim_end_matches('/').to_owned();
    collect_in_memory_vfs_recursive(vfs, &root_prefix, vfs.root_path(), 0, &mut acc)?;

    let ws_files_dir = store_dir.join(WORKSPACE_FILES_DIR_NAME);
    if ws_files_dir.is_dir() && canonical_or_raw(&ws_files_dir) != canonical_or_raw(&workdir) {
        collect_disk_workspace_files_recursive(&ws_files_dir, &ws_files_dir, 0, &mut acc);
    }
    Ok(CollectedWorkspaceTree {
        files: acc.files,
        dirs: acc.dirs.into_iter().collect(),
    })
}

fn ensure_no_symlink_components_under(base_dir: &Path, rel_dir: &Path) -> Result<(), ChatError> {
    let mut cursor = base_dir.to_path_buf();
    for comp in rel_dir.components() {
        if let Component::Normal(seg) = comp {
            cursor.push(seg);
            match std::fs::symlink_metadata(&cursor) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(ChatError::InvalidArgument {
                        reason: format!(
                            "refusing symlink directory component `{}` during BoxVfs restore",
                            cursor.display()
                        ),
                    });
                }
                Ok(_regular_dir) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
    }
    Ok(())
}

fn restore_workspace_tree_to_disk(
    base_dir: &Path,
    validated_dirs: &[String],
    validated_files: &[(String, &[u8])],
) -> Result<(), ChatError> {
    std::fs::create_dir_all(base_dir)?;
    for clean_dir in validated_dirs {
        let mut rel_dir_buf = PathBuf::new();
        for seg in clean_dir.split('/') {
            rel_dir_buf.push(seg);
        }
        ensure_no_symlink_components_under(base_dir, &rel_dir_buf)?;
        std::fs::create_dir_all(base_dir.join(&rel_dir_buf))?;
    }
    for (clean_rel, content) in validated_files {
        let mut rel_path_buf = PathBuf::new();
        for seg in clean_rel.split('/') {
            rel_path_buf.push(seg);
        }
        if let Some(parent_rel) = rel_path_buf.parent()
            && !parent_rel.as_os_str().is_empty()
        {
            ensure_no_symlink_components_under(base_dir, parent_rel)?;
            std::fs::create_dir_all(base_dir.join(parent_rel))?;
        }
        let disk_target = base_dir.join(&rel_path_buf);
        match std::fs::symlink_metadata(&disk_target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "refusing to overwrite symlink `{}` during BoxVfs restore",
                        disk_target.display()
                    ),
                });
            }
            Ok(_regular_file) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        std::fs::write(disk_target, content)?;
    }
    Ok(())
}

/// Validates all `box_vfs_files` and `box_vfs_dirs` paths and byte bounds upfront (fail-closed)
/// and restores nested entries into `box_vfs` (when provided), `<target_root>/workspace_files`,
/// and `workdir` (when distinct from `target_root`).
pub(super) fn validate_and_restore_box_vfs_files(
    box_vfs: Option<&InMemoryBoxVfs>,
    target_root: &Path,
    workdir: Option<&Path>,
    files: &BTreeMap<String, Vec<u8>>,
    dirs: &[String],
    policy: StateImportPolicy,
) -> Result<(), ChatError> {
    if files.len() > MAX_EXPORTED_BOX_VFS_FILES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "box_vfs_files entry count {} exceeds maximum {MAX_EXPORTED_BOX_VFS_FILES}",
                files.len()
            ),
        });
    }
    if dirs.len() > MAX_EXPORTED_BOX_VFS_FILES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "box_vfs_dirs entry count {} exceeds maximum {MAX_EXPORTED_BOX_VFS_FILES}",
                dirs.len()
            ),
        });
    }
    let mut validated_dirs: Vec<String> = Vec::with_capacity(dirs.len());
    for raw_dir in dirs {
        validated_dirs.push(validate_clean_box_vfs_relative_path(raw_dir)?);
    }
    let mut validated: Vec<(String, &[u8])> = Vec::with_capacity(files.len());
    let mut total_bytes = 0usize;
    for (raw_rel, content) in files {
        let clean_rel = validate_clean_box_vfs_relative_path(raw_rel)?;
        if content.len() > MAX_EXPORTED_BOX_VFS_FILE_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "box_vfs_files `{clean_rel}` size {} exceeds maximum {MAX_EXPORTED_BOX_VFS_FILE_BYTES} bytes",
                    content.len()
                ),
            });
        }
        total_bytes = total_bytes.saturating_add(content.len());
        if total_bytes > MAX_EXPORTED_BOX_VFS_TOTAL_BYTES {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "cumulative box_vfs_files size {total_bytes} exceeds maximum {MAX_EXPORTED_BOX_VFS_TOTAL_BYTES} bytes"
                ),
            });
        }
        validated.push((clean_rel, content.as_slice()));
    }

    let ws_files_dir = target_root.join(WORKSPACE_FILES_DIR_NAME);
    let distinct_workdir = workdir.filter(|wd| {
        is_distinct_workspace_dir(wd, target_root)
            && canonical_or_raw(wd) != canonical_or_raw(&ws_files_dir)
    });

    if policy == StateImportPolicy::ReplaceAll {
        if let Some(vfs) = box_vfs {
            let mut existing = WorkspaceExportAccumulator::new(true);
            let root_prefix = vfs.root_path().trim_end_matches('/').to_owned();
            collect_in_memory_vfs_recursive(vfs, &root_prefix, vfs.root_path(), 0, &mut existing)?;
            for rel in existing.files.keys() {
                let full_vfs = format!("{root_prefix}/{rel}");
                if let Err(err) = vfs.remove_file(&full_vfs) {
                    tracing::debug!(path = %full_vfs, error = %err, "skipped removing old VFS file on ReplaceAll");
                }
            }
        }
        if ws_files_dir.exists()
            && let Ok(meta) = std::fs::symlink_metadata(&ws_files_dir)
            && meta.file_type().is_dir()
            && let Err(err) = std::fs::remove_dir_all(&ws_files_dir)
        {
            tracing::warn!(error = %err, "failed clearing workspace_files directory on ReplaceAll");
        }
        if let Some(wd) = distinct_workdir {
            if is_strict_subpath_of(wd, target_root) {
                if wd.exists()
                    && let Ok(meta) = std::fs::symlink_metadata(wd)
                    && meta.file_type().is_dir()
                    && let Err(err) = std::fs::remove_dir_all(wd)
                {
                    tracing::warn!(path = %wd.display(), error = %err, "failed clearing app-local workdir on ReplaceAll");
                }
                if let Err(err) = std::fs::create_dir_all(wd) {
                    tracing::warn!(path = %wd.display(), error = %err, "failed recreating app-local workdir on ReplaceAll");
                }
            } else {
                tracing::warn!(
                    path = %wd.display(),
                    store = %target_root.display(),
                    "skipping destructive clear of external workdir outside store_dir on ReplaceAll"
                );
            }
        }
    }

    if validated.is_empty() && validated_dirs.is_empty() {
        return Ok(());
    }

    if let Some(vfs) = box_vfs {
        let vfs_root = vfs.root_path().trim_end_matches('/');
        for clean_dir in &validated_dirs {
            let full_vfs_dir = format!("{vfs_root}/{clean_dir}");
            vfs.create_dir_all(&full_vfs_dir)
                .map_err(|err| ChatError::Internal {
                    details: format!("failed creating BoxVfs dir `{full_vfs_dir}`: {err}"),
                })?;
        }
        for (clean_rel, content) in &validated {
            let full_vfs_path = format!("{vfs_root}/{clean_rel}");
            if let Some((parent_vfs, _)) = full_vfs_path.rsplit_once('/')
                && !parent_vfs.is_empty()
            {
                vfs.create_dir_all(parent_vfs)
                    .map_err(|err| ChatError::Internal {
                        details: format!("failed creating BoxVfs parent dir `{parent_vfs}`: {err}"),
                    })?;
            }
            vfs.write_file(&full_vfs_path, content)
                .map_err(|err| ChatError::Internal {
                    details: format!("failed writing BoxVfs file `{full_vfs_path}`: {err}"),
                })?;
        }
    }

    restore_workspace_tree_to_disk(&ws_files_dir, &validated_dirs, &validated)?;
    if let Some(wd) = distinct_workdir {
        restore_workspace_tree_to_disk(wd, &validated_dirs, &validated)?;
    }
    Ok(())
}

fn active_goal_to_persisted_record(
    conv_id: &str,
    goal: &ActiveGoalState,
    now_ms: u64,
) -> PersistedGoalRecord {
    let status = match &goal.status {
        GoalStatus::Active => "active".to_owned(),
        GoalStatus::DeferredAwaitingTasks => "deferred_awaiting_tasks".to_owned(),
        GoalStatus::Completed => "satisfied".to_owned(),
        GoalStatus::Paused { reason } => format!("{STATUS_PREFIX_PAUSED}{reason}"),
        GoalStatus::Halted { reason } => format!("{STATUS_PREFIX_HALTED}{reason}"),
    };
    let mut verdicts = Vec::new();
    if let Some(ref lv) = goal.last_verdict {
        let status_label = match lv.status {
            GoalVerdictStatus::Met => "Met",
            GoalVerdictStatus::NotYetMet => "NotYetMet",
            GoalVerdictStatus::Impossible => "Impossible",
        };
        verdicts.push(LedgerGoalVerdict {
            iteration: goal.turns_evaluated.max(1),
            status: status_label.to_owned(),
            met: lv.status == GoalVerdictStatus::Met,
            reason: lv.guidance_reason.clone(),
            evaluated_at_ms: now_ms,
        });
    }
    PersistedGoalRecord {
        goal_id: conv_id.to_owned(),
        run_id: conv_id.to_owned(),
        statement: goal.condition.clone(),
        iteration_count: goal.turns_evaluated,
        max_iterations: goal.max_goal_turns,
        status,
        verdicts,
        updated_at_ms: now_ms,
    }
}

fn persisted_record_to_active_goal(rec: &PersistedGoalRecord) -> Option<ActiveGoalState> {
    let mut state = match ActiveGoalState::new(rec.statement.clone()) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(
                goal_id = %rec.goal_id,
                error = %err,
                "skipping malformed goal record during state bundle restore"
            );
            return None;
        }
    };
    state.turns_evaluated = rec.iteration_count;
    if rec.max_iterations > 0 {
        state.max_goal_turns = rec.max_iterations;
    }
    state.status = if rec.status == "active" {
        GoalStatus::Active
    } else if rec.status == "deferred_awaiting_tasks" {
        GoalStatus::DeferredAwaitingTasks
    } else if rec.status == "satisfied" || rec.status == "completed" {
        GoalStatus::Completed
    } else if let Some(reason) = rec.status.strip_prefix(STATUS_PREFIX_PAUSED) {
        GoalStatus::Paused {
            reason: reason.to_owned(),
        }
    } else if let Some(reason) = rec.status.strip_prefix(STATUS_PREFIX_HALTED) {
        GoalStatus::Halted {
            reason: reason.to_owned(),
        }
    } else if rec.status == "impossible" {
        let reason = rec
            .verdicts
            .last()
            .map_or_else(|| "impossible".to_owned(), |v| v.reason.clone());
        GoalStatus::Halted { reason }
    } else if rec.status == "exhausted" {
        GoalStatus::Paused {
            reason: "budget exhausted".to_owned(),
        }
    } else {
        GoalStatus::Active
    };
    if let Some(last_v) = rec.verdicts.last() {
        let verdict_status = if last_v.met || last_v.status.eq_ignore_ascii_case("met") {
            GoalVerdictStatus::Met
        } else if last_v.status.eq_ignore_ascii_case("impossible") {
            GoalVerdictStatus::Impossible
        } else {
            GoalVerdictStatus::NotYetMet
        };
        state.last_verdict = Some(GoalJudgeVerdict {
            status: verdict_status,
            guidance_reason: last_v.reason.clone(),
        });
    }
    Some(state)
}

/// Collects real persisted `/goal` records across `DurableGoalLedger`, `AsyncExecutionContext.goals`,
/// and `RuntimePersistenceState.active_goals` (`Wave R3`).
pub(super) fn collect_export_goal_summaries(
    app: &ChatApp,
    store_dir: &Path,
    now_ms: u64,
) -> BTreeMap<String, PersistedGoalRecord> {
    let mut map = BTreeMap::new();
    if let Some(ref ledger) = app.inner.execution_context.goal_ledger {
        for rec in ledger.list_goals() {
            map.insert(rec.goal_id.clone(), rec);
        }
    }
    let disk_ledger_path = store_dir.join(GOAL_LEDGER_FILE_NAME);
    if disk_ledger_path.is_file()
        && let Ok(disk_ledger) = DurableGoalLedger::open(&disk_ledger_path)
    {
        for rec in disk_ledger.list_goals() {
            map.entry(rec.goal_id.clone()).or_insert(rec);
        }
    }
    {
        let goals_guard = match app.inner.execution_context.goals.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for summary in goals_guard.iter() {
            map.entry(summary.goal_id.clone())
                .or_insert_with(|| PersistedGoalRecord {
                    goal_id: summary.goal_id.clone(),
                    run_id: app.inner.execution_context.run_id.clone(),
                    statement: summary.statement.clone(),
                    iteration_count: summary.iteration_count,
                    max_iterations: summary.max_iterations,
                    status: summary.status.clone(),
                    verdicts: summary.verdict_history.clone(),
                    updated_at_ms: now_ms,
                });
        }
    }
    {
        let active_guard = match app.inner.runtime_persistence.active_goals.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for (conv_id, active_goal) in active_guard.iter() {
            let rec = active_goal_to_persisted_record(conv_id.as_str(), active_goal, now_ms);
            map.insert(conv_id.as_str().to_owned(), rec);
        }
    }
    map
}

/// Restores imported `goal_summaries` into `<target_root>/goal_ledger.json` (`Wave R3`).
pub(super) fn restore_goal_summaries_to_ledger_dir(
    target_root: &Path,
    goal_summaries: &BTreeMap<String, PersistedGoalRecord>,
    policy: StateImportPolicy,
) -> Result<(), ChatError> {
    let ledger_path = target_root.join(GOAL_LEDGER_FILE_NAME);
    if policy == StateImportPolicy::ReplaceAll
        && ledger_path.is_file()
        && let Err(err) = std::fs::remove_file(&ledger_path)
    {
        tracing::debug!(error = %err, "failed removing previous goal_ledger.json on ReplaceAll");
    }
    if goal_summaries.is_empty() {
        return Ok(());
    }
    let ledger = DurableGoalLedger::open(&ledger_path).map_err(|err| ChatError::Store {
        details: format!("failed opening goal_ledger.json: {err}"),
    })?;
    for (key, rec) in goal_summaries {
        let gid = if rec.goal_id.trim().is_empty() {
            key.as_str()
        } else {
            rec.goal_id.as_str()
        };
        if policy == StateImportPolicy::MergeKeepNewer
            && let Some(existing) = ledger.get_goal(gid)
            && existing.updated_at_ms > rec.updated_at_ms
        {
            continue;
        }
        ledger
            .register_goal(
                gid.to_owned(),
                rec.run_id.clone(),
                rec.statement.clone(),
                rec.max_iterations,
                rec.updated_at_ms,
            )
            .map_err(|err| ChatError::Store {
                details: format!("failed persisting goal `{gid}`: {err}"),
            })?;
        for verdict in &rec.verdicts {
            if let Err(err) = ledger.record_verdict(
                gid,
                verdict.status.clone(),
                verdict.met,
                verdict.reason.clone(),
                verdict.evaluated_at_ms,
            ) {
                tracing::debug!(goal_id = %gid, error = %err, "skipped replaying goal verdict");
            }
        }
    }
    Ok(())
}

/// Restores imported `goal_summaries` into live `ChatApp` state and `goal_ledger.json` (`Wave R3`).
pub(super) async fn restore_imported_goal_summaries_to_app(
    app: &ChatApp,
    target_root: &Path,
    goal_summaries: &BTreeMap<String, PersistedGoalRecord>,
    policy: StateImportPolicy,
) -> Result<(), ChatError> {
    restore_goal_summaries_to_ledger_dir(target_root, goal_summaries, policy)?;
    {
        let mut active_guard = match app.inner.runtime_persistence.active_goals.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if policy == StateImportPolicy::ReplaceAll {
            active_guard.clear();
        }
        for (key, rec) in goal_summaries {
            let conv_key = if rec.goal_id.trim().is_empty() {
                key.as_str()
            } else {
                rec.goal_id.as_str()
            };
            if let Some(restored_goal) = persisted_record_to_active_goal(rec) {
                let cid = ConversationId::new(conv_key);
                if policy == StateImportPolicy::ReplaceAll || !active_guard.contains_key(&cid) {
                    active_guard.insert(cid, restored_goal);
                }
            }
        }
    }
    {
        let mut summaries_guard = match app.inner.execution_context.goals.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if policy == StateImportPolicy::ReplaceAll {
            summaries_guard.clear();
        }
        for rec in goal_summaries.values() {
            let sum = rec.to_summary();
            if let Some(existing) = summaries_guard
                .iter_mut()
                .find(|g| g.goal_id == sum.goal_id)
            {
                *existing = sum;
            } else {
                summaries_guard.push(sum);
            }
        }
    }
    let _snap = app
        .inner
        .execution_context
        .refresh_activity_snapshot(crate::scripts::now_unix_ms());
    if !goal_summaries.is_empty() {
        let _saved = app.save_app_state_snapshot().await?;
    }
    Ok(())
}
