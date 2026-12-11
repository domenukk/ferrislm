#![forbid(unsafe_code)]
//! Remote vs. local model selector classification and ready local checkpoint lookup.

use std::sync::Arc;

use flm_chat::ChatApp;

const SLASH_MODEL_COMMAND_PREFIX: &str = "/model";
const SELECTOR_AUTO: &str = "auto";
const SELECTOR_TIER_PREFIX: &str = "tier:";
const ROUTING_WEBGPU_BROWSER: &str = "webgpu_browser";
const EXT_GGUF: &str = "gguf";
const EXT_SAFETENSORS: &str = "safetensors";
const EXT_PYTORCH_BIN: &str = "bin";
const EXT_FLMQ: &str = "flmq";
const EXT_FLM: &str = "flm";
const EXT_STRX: &str = "strx";
const STRATA_SKELETON_FILE: &str = "model-skeleton.gguf";
const STRATA_ALT_SKELETON_FILE: &str = "strata_skeleton.gguf";
const STRATA_NATIVE_EXPERTS_FILE: &str = "native_experts.txt";
const PLE_FILE_PREFIX: &str = "ple-";
const PART_FILE_SUFFIX: &str = ".part";
const MMPROJ_MARKER: &str = "mmproj";
const FILE_URI_PREFIX: &str = "file://";
const ANDROID_CONTENT_URI_PREFIX: &str = "content://";
const UNC_PATH_PREFIX: &str = r"\\";

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    starts_with_ignore_ascii_case(s, prefix).then(|| &s[prefix.len()..])
}

fn matches_configured_peer(app: &ChatApp, cfg: &flm_config::FlmConfig, selector: &str) -> bool {
    cfg.placement
        .peers
        .iter()
        .chain(app.inner().config.agent_config.placement.peers.iter())
        .any(|peer| {
            let name = peer.name.trim();
            !name.is_empty()
                && (name.eq_ignore_ascii_case(selector)
                    || strip_prefix_ignore_ascii_case(selector, name)
                        .is_some_and(|rest| rest.starts_with('/')))
        })
}

/// Returns `true` when active execution or `[routing].default` explicitly targets a remote backend.
#[must_use]
pub fn is_remote_execution_or_routing_active(app: &ChatApp) -> bool {
    if app.capabilities().execution_path == flm_agent::ExecutionPath::Remote {
        return true;
    }
    let cfg = app.config_snapshot();
    let routing_default = cfg.routing.default.trim();
    if routing_default.is_empty()
        || routing_default.eq_ignore_ascii_case(crate::names::ROUTING_DEFAULT_LOCAL)
        || routing_default.eq_ignore_ascii_case(SELECTOR_AUTO)
        || routing_default.eq_ignore_ascii_case(ROUTING_WEBGPU_BROWSER)
        || flm_config::is_os_system_model_id(routing_default)
    {
        return false;
    }
    if routing_default.eq_ignore_ascii_case(flm_config::IMPLICIT_REMOTE_BACKEND_ID)
        || starts_with_ignore_ascii_case(routing_default, crate::names::REMOTE_MODEL_PREFIX)
    {
        return true;
    }
    if let Some(slot_str) = strip_prefix_ignore_ascii_case(routing_default, SELECTOR_TIER_PREFIX) {
        return slot_str
            .trim()
            .parse::<flm_config::ModelTierSlot>()
            .is_ok_and(flm_config::ModelTierSlot::is_cloud);
    }
    cfg.model_tiers.find_remote_model(routing_default).is_some()
        || cfg.backends.remote.iter().any(|b| {
            let bid = b.id.trim();
            !bid.is_empty() && bid.eq_ignore_ascii_case(routing_default)
        })
        || matches_configured_peer(app, &cfg, routing_default)
}

pub(super) fn is_unambiguous_remote_namespace_selector(app: &ChatApp, raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if starts_with_ignore_ascii_case(trimmed, crate::names::REMOTE_MODEL_PREFIX)
        || trimmed.eq_ignore_ascii_case(flm_config::IMPLICIT_REMOTE_BACKEND_ID)
    {
        return true;
    }
    if let Some(slot_str) = strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX) {
        return slot_str
            .trim()
            .parse::<flm_config::ModelTierSlot>()
            .is_ok_and(flm_config::ModelTierSlot::is_cloud);
    }
    let cfg = app.config_snapshot();
    if cfg.model_tiers.remote_models.iter().any(|entry| {
        let rid = entry.resolved_id();
        rid.contains('/') && rid.eq_ignore_ascii_case(trimmed)
    }) {
        return true;
    }
    cfg.placement
        .peers
        .iter()
        .chain(app.inner().config.agent_config.placement.peers.iter())
        .any(|peer| {
            let name = peer.name.trim();
            !name.is_empty()
                && strip_prefix_ignore_ascii_case(trimmed, name)
                    .is_some_and(|rest| rest.starts_with('/'))
        })
}

/// Returns `true` if `model_id` explicitly refers to a configured remote catalogue, peer, or remote backend model.
#[must_use]
pub fn is_known_remote_model_selector(app: &ChatApp, model_id: &str) -> bool {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_unambiguous_remote_namespace_selector(app, trimmed) {
        return true;
    }
    if strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX).is_some() {
        return false;
    }
    let cfg = app.config_snapshot();
    cfg.model_tiers.find_remote_model(trimmed).is_some()
        || cfg.backends.remote.iter().any(|b| {
            let bid = b.id.trim();
            (!bid.is_empty() && bid.eq_ignore_ascii_case(trimmed))
                || b.default_model
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|dm| !dm.is_empty() && dm.eq_ignore_ascii_case(trimmed))
                || b.models
                    .iter()
                    .map(|m| m.trim())
                    .any(|m| !m.is_empty() && m.eq_ignore_ascii_case(trimmed))
        })
        || matches_configured_peer(app, &cfg, trimmed)
}

fn is_readable_regular_file(path: &std::path::Path) -> bool {
    if !path.is_file() {
        return false;
    }
    match std::fs::File::open(path) {
        Ok(file) => {
            drop(file);
            true
        }
        Err(err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                path = %path.display(),
                error = %err,
                "checkpoint file is not readable"
            );
            false
        }
    }
}

fn is_non_mmproj_gguf_path(path: &std::path::Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
        && path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| !name.to_ascii_lowercase().contains(MMPROJ_MARKER))
}

fn has_windows_drive_prefix(s: &str) -> bool {
    let bytes = s.as_bytes();
    matches!(
        (bytes.first(), bytes.get(1), bytes.get(2)),
        (Some(drive), Some(b':'), Some(b'\\' | b'/')) if drive.is_ascii_alphabetic()
    )
}

/// Returns `true` when `raw` syntactically names a local filesystem path, Windows drive/UNC path,
/// `file://` URI, or Android `content://` SAF URI (never matching Hub `org/repo` or `cloud:`/`os/`).
#[must_use]
pub fn looks_like_local_disk_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || starts_with_ignore_ascii_case(trimmed, crate::names::OS_SYSTEM_MODEL_PREFIX)
        || starts_with_ignore_ascii_case(trimmed, crate::names::REMOTE_MODEL_PREFIX)
        || starts_with_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX)
    {
        return false;
    }
    trimmed.starts_with('/')
        || trimmed.starts_with(UNC_PATH_PREFIX)
        || has_windows_drive_prefix(trimmed)
        || starts_with_ignore_ascii_case(trimmed, FILE_URI_PREFIX)
        || starts_with_ignore_ascii_case(trimmed, ANDROID_CONTENT_URI_PREFIX)
}

const fn parse_ascii_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn decode_file_uri_path(raw_uri: &str) -> Option<std::path::PathBuf> {
    let rest = strip_prefix_ignore_ascii_case(raw_uri.trim(), FILE_URI_PREFIX)?;
    let path_part = if let Some(after_localhost) = strip_prefix_ignore_ascii_case(rest, "localhost")
        && after_localhost.starts_with('/')
    {
        after_localhost
    } else {
        rest
    };
    let normalized = if let Some(after_slash) = path_part.strip_prefix('/')
        && has_windows_drive_prefix(after_slash)
    {
        after_slash
    } else {
        path_part
    };
    let bytes = normalized.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while let Some(&byte) = bytes.get(idx) {
        if byte == b'%'
            && let (Some(&hi), Some(&lo)) = (bytes.get(idx + 1), bytes.get(idx + 2))
            && let (Some(h), Some(l)) = (parse_ascii_hex_nibble(hi), parse_ascii_hex_nibble(lo))
        {
            out.push((h << 4) | l);
            idx += 3;
        } else {
            out.push(byte);
            idx += 1;
        }
    }
    match String::from_utf8(out) {
        Ok(decoded) => Some(std::path::PathBuf::from(decoded)),
        Err(err) => {
            tracing::debug!(
                target: crate::names::TARGET_FLM_FFI,
                error = %err,
                "invalid UTF-8 in file:// checkpoint URI"
            );
            None
        }
    }
}

fn is_strata_pack_directory(dir: &std::path::Path) -> bool {
    is_readable_regular_file(&dir.join(STRATA_SKELETON_FILE))
        && is_readable_regular_file(&dir.join(STRATA_NATIVE_EXPERTS_FILE))
}

fn inspect_checkpoint_directory_bytes(dir: &std::path::Path) -> Result<u64, flm_chat::ChatError> {
    let is_strata = is_strata_pack_directory(dir);
    let has_config = is_readable_regular_file(&dir.join(flm_chat::FILE_CONFIG_JSON));
    let has_spec = is_readable_regular_file(&dir.join(flm_chat::FILE_MODEL_SPEC));
    let entries = std::fs::read_dir(dir).map_err(|err| flm_chat::ChatError::InvalidArgument {
        reason: format!(
            "cannot read checkpoint directory '{}': {err}",
            dir.display()
        ),
    })?;
    let mut safetensors_count = 0_usize;
    let mut safetensors_bytes = 0_u64;
    let mut gguf_count = 0_usize;
    let mut gguf_bytes = 0_u64;
    let mut bin_count = 0_usize;
    let mut bin_bytes = 0_u64;
    for entry_res in entries {
        let dir_entry = match entry_res {
            Ok(de) => de,
            Err(err) => {
                tracing::debug!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %err,
                    "skipping unreadable entry while validating local checkpoint directory"
                );
                continue;
            }
        };
        let child = dir_entry.path();
        if !is_readable_regular_file(&child) {
            continue;
        }
        let file_len = std::fs::metadata(&child).map_or(0, |m| m.len());
        if child
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
        {
            safetensors_count = safetensors_count.saturating_add(1);
            safetensors_bytes = safetensors_bytes.saturating_add(file_len);
        } else if is_non_mmproj_gguf_path(&child) {
            gguf_count = gguf_count.saturating_add(1);
            gguf_bytes = gguf_bytes.saturating_add(file_len);
        } else if child
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_PYTORCH_BIN))
        {
            bin_count = bin_count.saturating_add(1);
            bin_bytes = bin_bytes.saturating_add(file_len);
        }
    }
    if is_strata {
        return Ok(gguf_bytes.saturating_add(bin_bytes));
    }
    if has_config && safetensors_count > 0 {
        return Ok(safetensors_bytes);
    }
    if gguf_count > 0 {
        return Ok(gguf_bytes);
    }
    if has_spec {
        return Ok(safetensors_bytes.saturating_add(gguf_bytes));
    }
    if bin_count > 0 {
        return Err(flm_chat::ChatError::InvalidArgument {
            reason: format!(
                "unsupported PyTorch .bin checkpoint in '{}': convert weights to .safetensors (with config.json) or .gguf",
                dir.display()
            ),
        });
    }
    Err(flm_chat::ChatError::InvalidArgument {
        reason: format!(
            "directory '{}' is not a valid model checkpoint (expected config.json + .safetensors, model_spec.json, or .gguf weights)",
            dir.display()
        ),
    })
}

/// Validates a local disk checkpoint file or folder and resolves its mountable path plus total
/// weight size in bytes.
///
/// Accepts checkpoint directories (`config.json` + `.safetensors`, `model_spec.json`, or single /
/// sharded `.gguf`), single non-`mmproj` `.gguf` files, and single `.safetensors` files (resolved
/// to their parent directory containing `config.json` or `model_spec.json`).
///
/// # Errors
/// Returns [`flm_chat::ChatError`] if `raw` does not exist, points to an unsupported `.bin` file,
/// or lacks required checkpoint metadata/weights.
pub fn validate_local_disk_checkpoint(
    raw: &str,
) -> Result<(std::path::PathBuf, u64), flm_chat::ChatError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(flm_chat::ChatError::MalformedId {
            details: "local checkpoint path must be non-empty and free of null bytes".to_owned(),
        });
    }
    if starts_with_ignore_ascii_case(trimmed, ANDROID_CONTENT_URI_PREFIX) {
        return Err(flm_chat::ChatError::InvalidArgument {
            reason: format!(
                "Android SAF URI '{trimmed}' cannot be memory-mapped directly; stage or select a readable local checkpoint path"
            ),
        });
    }
    let candidate = if starts_with_ignore_ascii_case(trimmed, FILE_URI_PREFIX) {
        decode_file_uri_path(trimmed).ok_or_else(|| flm_chat::ChatError::InvalidArgument {
            reason: format!("invalid file:// checkpoint URI '{trimmed}'"),
        })?
    } else {
        std::path::PathBuf::from(trimmed)
    };

    if candidate.is_file() {
        if !is_readable_regular_file(&candidate) {
            return Err(flm_chat::ChatError::InvalidArgument {
                reason: format!("checkpoint file '{}' is not readable", candidate.display()),
            });
        }
        if is_non_mmproj_gguf_path(&candidate) {
            let len = std::fs::metadata(&candidate).map_or(0, |m| m.len());
            return Ok((candidate, len));
        }
        if candidate
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
        {
            let parent = candidate
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .ok_or_else(|| flm_chat::ChatError::InvalidArgument {
                    reason: format!(
                        "SafeTensors file '{}' must reside inside a checkpoint directory with config.json",
                        candidate.display()
                    ),
                })?;
            let has_meta = is_readable_regular_file(&parent.join(flm_chat::FILE_CONFIG_JSON))
                || is_readable_regular_file(&parent.join(flm_chat::FILE_MODEL_SPEC));
            if !has_meta {
                return Err(flm_chat::ChatError::InvalidArgument {
                    reason: format!(
                        "SafeTensors file '{}' requires config.json or model_spec.json in parent directory '{}'",
                        candidate.display(),
                        parent.display()
                    ),
                });
            }
            let dir_bytes = inspect_checkpoint_directory_bytes(parent)?;
            return Ok((parent.to_path_buf(), dir_bytes));
        }
        return Err(flm_chat::ChatError::InvalidArgument {
            reason: format!(
                "unsupported checkpoint file '{}': expected .gguf, .safetensors (inside a directory with config.json), or a checkpoint folder",
                candidate.display()
            ),
        });
    }

    if candidate.is_dir() {
        let dir_bytes = inspect_checkpoint_directory_bytes(&candidate)?;
        return Ok((candidate, dir_bytes));
    }

    Err(flm_chat::ChatError::InvalidArgument {
        reason: format!("checkpoint path '{trimmed}' does not exist"),
    })
}

fn dir_has_part_file(dir: &std::path::Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = match std::fs::read_dir(&cur) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    path = %cur.display(),
                    error = %err,
                    "skipping unreadable directory during .part readiness check"
                );
                continue;
            }
        };
        for item in entries {
            let dir_entry = match item {
                Ok(de) => de,
                Err(err) => {
                    tracing::trace!(
                        target: crate::names::TARGET_FLM_FFI,
                        error = %err,
                        "skipping unreadable entry during .part readiness check"
                    );
                    continue;
                }
            };
            let child_path = dir_entry.path();
            let meta = match std::fs::symlink_metadata(&child_path) {
                Ok(m) => m,
                Err(err) => {
                    tracing::trace!(
                        target: crate::names::TARGET_FLM_FFI,
                        path = %child_path.display(),
                        error = %err,
                        "failed stat during .part readiness check"
                    );
                    continue;
                }
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(child_path);
            } else if dir_entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.to_ascii_lowercase().ends_with(PART_FILE_SUFFIX))
            {
                return true;
            }
        }
    }
    false
}

fn is_ready_weight_file_path(path: &std::path::Path) -> bool {
    if !is_readable_regular_file(path) {
        return false;
    }
    if path.extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case(EXT_SAFETENSORS)
            || ext.eq_ignore_ascii_case(EXT_FLMQ)
            || ext.eq_ignore_ascii_case(EXT_FLM)
            || ext.eq_ignore_ascii_case(EXT_STRX)
    }) {
        return true;
    }
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        if name.eq_ignore_ascii_case(STRATA_ALT_SKELETON_FILE) {
            return true;
        }
        let lower = name.to_ascii_lowercase();
        if is_non_mmproj_gguf_path(path)
            && lower != STRATA_SKELETON_FILE
            && !lower.starts_with(PLE_FILE_PREFIX)
        {
            return true;
        }
    }
    false
}

fn entry_is_ready_on_disk(entry: &flm_chat::ModelEntry) -> bool {
    if !entry.status.is_ready() {
        return false;
    }
    if entry.path.is_file() {
        return is_non_mmproj_gguf_path(&entry.path) && is_readable_regular_file(&entry.path);
    }
    if !entry.path.is_dir() || dir_has_part_file(&entry.path) {
        return false;
    }
    if is_readable_regular_file(&entry.path.join(STRATA_ALT_SKELETON_FILE)) {
        return true;
    }
    if is_strata_pack_directory(&entry.path) || flm_get::is_strata_pack_dir(&entry.path) {
        return flm_get::inspect_local_strata_pack(&entry.path)
            .is_some_and(|summary| summary.is_complete());
    }
    let config_path = entry.path.join(flm_chat::FILE_CONFIG_JSON);
    if config_path.exists() && !is_readable_regular_file(&config_path) {
        return false;
    }
    let spec_path = entry.path.join(flm_chat::FILE_MODEL_SPEC);
    if spec_path.exists() && !is_readable_regular_file(&spec_path) {
        return false;
    }
    let entries = match std::fs::read_dir(&entry.path) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(
                target: crate::names::TARGET_FLM_FFI,
                path = %entry.path.display(),
                error = %err,
                "failed reading model directory during readiness check"
            );
            return false;
        }
    };
    for item in entries {
        let dir_entry = match item {
            Ok(de) => de,
            Err(err) => {
                tracing::trace!(
                    target: crate::names::TARGET_FLM_FFI,
                    error = %err,
                    "skipping unreadable model directory entry"
                );
                continue;
            }
        };
        if is_ready_weight_file_path(&dir_entry.path()) {
            return true;
        }
    }
    false
}

/// Resolves an explicit remote, OS, peer, or cloud-tier selector to its concrete target model ID
/// for `ChatApp::mount_tier_target_backend`.
#[must_use]
pub(crate) fn resolve_explicit_tier_or_remote_target_id(app: &ChatApp, raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(rest) = strip_prefix_ignore_ascii_case(trimmed, crate::names::REMOTE_MODEL_PREFIX) {
        return rest.trim().to_owned();
    }
    if let Some(slot_str) = strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX)
        && let Ok(slot) = slot_str.trim().parse::<flm_config::ModelTierSlot>()
        && let Ok(snap) = app.config_service().snapshot()
        && let Some(active_id) = snap.config.model_tiers.active.get(slot)
    {
        let clean = active_id.trim();
        if !clean.is_empty() {
            return clean.to_owned();
        }
    }
    trimmed.to_owned()
}

pub(super) async fn find_ready_installed_local_checkpoint(
    app: &Arc<ChatApp>,
    model_id: &str,
) -> Option<flm_chat::ModelEntry> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    {
        let cat = app.catalogue().read().await;
        if let Some(entry) = cat
            .get_model(trimmed)
            .filter(|e| entry_is_ready_on_disk(e))
            .cloned()
        {
            return Some(entry);
        }
    }
    let scan_res = {
        let mut cat = app.catalogue().write().await;
        cat.scan_if_stale().await
    };
    if let Err(err) = scan_res {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            error = %err,
            "catalogue scan_if_stale failed during local checkpoint lookup"
        );
    }
    let cat = app.catalogue().read().await;
    if let Some(entry) = cat
        .get_model(trimmed)
        .filter(|e| entry_is_ready_on_disk(e))
        .cloned()
    {
        return Some(entry);
    }
    drop(cat);
    if looks_like_local_disk_path(trimmed) || std::path::Path::new(trimmed).exists() {
        match validate_local_disk_checkpoint(trimmed) {
            Ok((mount_path, disk_bytes)) => {
                return Some(flm_chat::ModelEntry::new(
                    trimmed,
                    mount_path,
                    flm_chat::ModelStatus::Ready,
                    disk_bytes,
                    None,
                ));
            }
            Err(err) => {
                tracing::debug!(
                    target: crate::names::TARGET_FLM_FFI,
                    selector = %trimmed,
                    error = %err,
                    "external local checkpoint validation failed"
                );
            }
        }
    }
    None
}

/// Resolves `raw` to a local model identifier when `raw` explicitly names an installed local
/// checkpoint or non-remote local model/tier selector.
pub(crate) async fn resolve_explicit_local_selector(
    app: &Arc<ChatApp>,
    raw: &str,
) -> Option<String> {
    if is_unambiguous_remote_namespace_selector(app, raw) {
        return None;
    }
    let model_id = normalize_explicit_model_selector(app, raw)?;
    if is_unambiguous_remote_namespace_selector(app, &model_id) {
        return None;
    }
    if find_ready_installed_local_checkpoint(app, &model_id)
        .await
        .is_some()
    {
        return Some(model_id);
    }
    (!is_known_remote_model_selector(app, &model_id)).then_some(model_id)
}

/// Returns `true` when `raw` is the `"auto"` or `"tier:auto"` dynamic routing selector.
#[must_use]
pub(crate) fn is_auto_routing_selector(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.eq_ignore_ascii_case(SELECTOR_AUTO)
        || strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX)
            .is_some_and(|rest| rest.trim().eq_ignore_ascii_case(SELECTOR_AUTO))
}

pub(super) async fn resolve_explicit_input_local_model_id(
    app: &Arc<ChatApp>,
    input: Option<&flm_chat::UserInput>,
) -> Option<String> {
    let inp = input?;
    if inp.attachments.is_empty()
        && let Some(rest) = inp.text.trim().strip_prefix(SLASH_MODEL_COMMAND_PREFIX)
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        && let Some(model_id) = resolve_explicit_local_selector(app, rest).await
    {
        return Some(model_id);
    }
    if let Some(ref ov) = inp.model_override
        && let Some(model_id) = resolve_explicit_local_selector(app, ov).await
    {
        return Some(model_id);
    }
    None
}

pub(super) fn normalize_explicit_model_selector(app: &Arc<ChatApp>, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(SELECTOR_AUTO)
        || flm_config::is_os_system_model_id(trimmed)
    {
        return None;
    }
    if let Some(slot_str) = strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX) {
        let cleaned_slot = slot_str.trim();
        if cleaned_slot.eq_ignore_ascii_case(SELECTOR_AUTO) {
            return None;
        }
        let slot = match cleaned_slot.parse::<flm_config::ModelTierSlot>() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, slot = slot_str, "unrecognized tier selector in mount");
                return None;
            }
        };
        if !slot.is_local() {
            return None;
        }
        let snap = match app.config_service().snapshot() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "config snapshot unavailable in mount");
                return None;
            }
        };
        if let Some(model_id) = snap.config.model_tiers.active.get(slot) {
            let resolved = model_id.trim();
            if !resolved.is_empty() && !flm_config::is_os_system_model_id(resolved) {
                return Some(resolved.to_owned());
            }
        }
        return None;
    }
    Some(trimmed.to_owned())
}

pub(super) async fn resolve_requested_local_model_id(
    app: &Arc<ChatApp>,
    conv: Option<&flm_chat::ConversationId>,
    input: Option<&flm_chat::UserInput>,
) -> Option<String> {
    if let Some(explicit_id) = resolve_explicit_input_local_model_id(app, input).await {
        return Some(explicit_id);
    }
    let (default_preset_model, all_presets_same_model) = {
        let presets = app.presets().read().await;
        let def_model = presets
            .get(&flm_chat::PresetId::assistant())
            .and_then(|p| p.model.clone());
        let all_same = presets
            .list()
            .into_iter()
            .all(|p| p.model.is_none() || p.model == def_model);
        drop(presets);
        (def_model, all_same)
    };
    if !all_presets_same_model
        && let Some(conv_id) = conv
        && let Ok(tree) = app.get_conversation(conv_id).await
    {
        let preset_model = app
            .presets()
            .read()
            .await
            .get(&tree.preset)
            .and_then(|p| p.model.clone());
        if let Some(ref pm) = preset_model
            && let Some(model_id) = normalize_explicit_model_selector(app, pm)
        {
            return Some(model_id);
        }
    }
    if let Some(ref dm) = default_preset_model
        && let Some(model_id) = normalize_explicit_model_selector(app, dm)
    {
        return Some(model_id);
    }
    // No explicit or preset selection (e.g. right after boot): resume the model that produced the
    // conversation's latest reply, so restoring a conversation does not mount an arbitrary ready
    // model only to evict it again when the conversation's own model is requested.
    if let Some(conv_id) = conv
        && let Ok(tree) = app.get_conversation(conv_id).await
        && let Some(last_model) = tree
            .active_messages_with_resolved_refs()
            .iter()
            .rev()
            .filter(|m| m.role == flm_agent::Role::Assistant)
            .find_map(|m| m.meta.model.clone())
        && let Some(model_id) = normalize_explicit_model_selector(app, &last_model)
        && app.model_status(&model_id).await.is_ready()
    {
        return Some(model_id);
    }
    None
}

fn resolve_os_system_selector(app: &Arc<ChatApp>, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if flm_config::is_os_system_model_id(trimmed) {
        return Some(trimmed.to_owned());
    }
    if let Some(slot_str) = strip_prefix_ignore_ascii_case(trimmed, SELECTOR_TIER_PREFIX)
        && let Ok(slot) = slot_str.trim().parse::<flm_config::ModelTierSlot>()
        && let Ok(snap) = app.config_service().snapshot()
        && let Some(model_id) = snap.config.model_tiers.active.get(slot)
    {
        let resolved = model_id.trim();
        if flm_config::is_os_system_model_id(resolved) {
            return Some(resolved.to_owned());
        }
    }
    None
}

pub(super) async fn mount_requested_os_system_model_if_any(
    app: &Arc<ChatApp>,
    conv: Option<&flm_chat::ConversationId>,
    input: Option<&flm_chat::UserInput>,
) -> bool {
    let mut os_target: Option<String> = None;
    if let Some(inp) = input {
        if inp.attachments.is_empty()
            && let Some(rest) = inp.text.trim().strip_prefix(SLASH_MODEL_COMMAND_PREFIX)
            && (rest.is_empty() || rest.starts_with(char::is_whitespace))
            && let Some(os_id) = resolve_os_system_selector(app, rest)
        {
            os_target = Some(os_id);
        } else if let Some(ref ov) = inp.model_override {
            if let Some(os_id) = resolve_os_system_selector(app, ov) {
                os_target = Some(os_id);
            } else if !ov.trim().is_empty() {
                // Explicit non-OS override (local, auto, cloud): do not hijack via preset.
                return false;
            }
        }
    }
    if os_target.is_none()
        && let Some(conv_id) = conv
        && let Ok(tree) = app.get_conversation(conv_id).await
    {
        let preset_model = app
            .presets()
            .read()
            .await
            .get(&tree.preset)
            .and_then(|p| p.model.clone());
        if let Some(ref pm) = preset_model {
            os_target = resolve_os_system_selector(app, pm);
        }
    }
    if os_target.is_none() {
        let def_model = app
            .presets()
            .read()
            .await
            .get(&flm_chat::PresetId::assistant())
            .and_then(|p| p.model.clone());
        if let Some(ref dm) = def_model {
            os_target = resolve_os_system_selector(app, dm);
        }
    }
    let Some(os_id) = os_target else {
        return false;
    };
    if let Err(err) = app.mount_os_system_backend(&os_id) {
        tracing::debug!(
            target: crate::names::TARGET_FLM_FFI,
            model_id = %os_id,
            error = %err,
            "mount_os_system_backend note during ensure_target_model_mounted"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_looks_like_local_disk_path_covers_drives_unc_saf_and_rejects_hub_ids() {
        for valid in [
            "/models/qwen",
            r"A:\models\qwen.gguf",
            r"E:\ai\model.safetensors",
            r"z:/weights/checkpoint",
            r"\\nas\models\qwen3",
            concat!("file:", "///tmp/model.gguf"),
            concat!("file:", "///E:/models/qwen.gguf"),
            "content://com.android.externalstorage.documents/tree/primary%3AModels",
        ] {
            assert!(
                looks_like_local_disk_path(valid),
                "expected true for {valid}"
            );
        }
        for non_path in [
            "",
            "edge0-8b",
            "Qwen/Qwen3-4B",
            "cloud:openai/gpt-4o",
            "os/gemini-nano",
            "tier:small",
            "https://huggingface.co/Qwen/Qwen3-4B",
        ] {
            assert!(
                !looks_like_local_disk_path(non_path),
                "expected false for {non_path}"
            );
        }
    }

    #[test]
    fn test_validate_local_disk_checkpoint_resolves_safetensors_parent_and_rejects_bin() {
        let tmp = tempfile::tempdir().expect("tempdir");

        let st_dir = tmp.path().join("st_model");
        std::fs::create_dir_all(&st_dir).expect("mkdir");
        std::fs::write(st_dir.join("config.json"), b"{}").expect("write config");
        let shard1 = st_dir.join("model-00001-of-00002.safetensors");
        let shard2 = st_dir.join("model-00002-of-00002.safetensors");
        std::fs::write(&shard1, vec![0_u8; 32]).expect("write shard1");
        std::fs::write(&shard2, vec![0_u8; 48]).expect("write shard2");

        let (resolved_dir, bytes) =
            validate_local_disk_checkpoint(&shard1.to_string_lossy()).expect("safetensors parent");
        assert_eq!(resolved_dir, st_dir);
        assert_eq!(bytes, 80);

        let orphan_dir = tmp.path().join("orphan_st");
        std::fs::create_dir_all(&orphan_dir).expect("mkdir");
        let orphan_st = orphan_dir.join("model.safetensors");
        std::fs::write(&orphan_st, vec![0_u8; 16]).expect("write orphan");
        assert!(validate_local_disk_checkpoint(&orphan_st.to_string_lossy()).is_err());

        let bin_file = tmp.path().join("pytorch_model.bin");
        std::fs::write(&bin_file, vec![0_u8; 16]).expect("write bin");
        assert!(validate_local_disk_checkpoint(&bin_file.to_string_lossy()).is_err());

        let gguf_file = tmp.path().join("tiny.gguf");
        std::fs::write(&gguf_file, b"GGUF\0").expect("write gguf");
        let (resolved_gguf, gguf_bytes) =
            validate_local_disk_checkpoint(&gguf_file.to_string_lossy()).expect("gguf file");
        assert_eq!(resolved_gguf, gguf_file);
        assert_eq!(gguf_bytes, 5);

        assert!(
            validate_local_disk_checkpoint(&tmp.path().join("missing.gguf").to_string_lossy())
                .is_err()
        );
    }

    #[test]
    fn test_validate_local_disk_checkpoint_recognizes_strata_pack_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let pack_dir = tmp.path().join("strata-pack-test");
        std::fs::create_dir_all(&pack_dir).expect("mkdir");
        std::fs::write(pack_dir.join(STRATA_SKELETON_FILE), vec![0_u8; 64]).expect("skeleton");
        std::fs::write(pack_dir.join(STRATA_NATIVE_EXPERTS_FILE), b"layer0").expect("experts");
        std::fs::write(pack_dir.join("experts.bin"), vec![0_u8; 128]).expect("experts.bin");

        let (resolved, bytes) =
            validate_local_disk_checkpoint(&pack_dir.to_string_lossy()).expect("strata pack dir");
        assert_eq!(resolved, pack_dir);
        assert_eq!(
            bytes,
            64 + 128,
            "expected strata pack weight bytes (skeleton + experts.bin)"
        );
    }

    #[test]
    fn test_entry_is_ready_on_disk_rejects_bare_config_and_part_files_and_accepts_weights() {
        let tmp = tempfile::tempdir().expect("tempdir");

        let bare_cfg = tmp.path().join("bare-config");
        std::fs::create_dir_all(&bare_cfg).expect("mkdir bare-config");
        std::fs::write(bare_cfg.join("config.json"), b"{}").expect("write config.json");
        let bare_entry = flm_chat::ModelEntry::new(
            "bare-config",
            bare_cfg,
            flm_chat::ModelStatus::Ready,
            2,
            None,
        );
        assert!(
            !entry_is_ready_on_disk(&bare_entry),
            "bare config.json without weight files must not be ready on disk"
        );

        let with_part = tmp.path().join("with-part");
        std::fs::create_dir_all(&with_part).expect("mkdir with-part");
        std::fs::write(with_part.join("config.json"), b"{}").expect("write config");
        std::fs::write(with_part.join("model.safetensors"), b"weights").expect("write weights");
        std::fs::write(with_part.join("shard.safetensors.part"), b"partial").expect("write part");
        let part_entry = flm_chat::ModelEntry::new(
            "with-part",
            with_part,
            flm_chat::ModelStatus::Ready,
            16,
            None,
        );
        assert!(
            !entry_is_ready_on_disk(&part_entry),
            "directory containing .part file must not be ready on disk"
        );

        for (dir_name, weight_file) in [
            ("st-ready", "model.safetensors"),
            ("flmq-ready", "weights.flmq"),
            ("strx-ready", "experts.strx"),
            ("strata-alt", STRATA_ALT_SKELETON_FILE),
        ] {
            let dir = tmp.path().join(dir_name);
            std::fs::create_dir_all(&dir).expect("mkdir");
            std::fs::write(dir.join("config.json"), b"{}").expect("write config");
            std::fs::write(dir.join(weight_file), b"weights").expect("write weight");
            let entry =
                flm_chat::ModelEntry::new(dir_name, dir, flm_chat::ModelStatus::Ready, 9, None);
            assert!(
                entry_is_ready_on_disk(&entry),
                "directory with {weight_file} and zero .part files must be ready on disk"
            );
        }
    }
}
