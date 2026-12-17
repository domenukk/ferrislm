//! Checkpoint verification, `ModelSpec` loading, and hub download helpers for [`super::ModelCatalogue`].

use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use flm_common::ModelSpec;

use super::{ChatError, ModelEntry};
#[cfg(all(test, not(target_arch = "wasm32")))]
use super::{DIR_MODELS, FILE_FAILED_MARKER, ModelCatalogue};
#[cfg(not(target_arch = "wasm32"))]
use super::{FILE_CONFIG_JSON, FILE_MODEL_SPEC, inspect_model_directory};

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, serde::Deserialize)]
struct SafetensorsIndexManifest {
    #[serde(rename = "weight_map", default)]
    weight_map: std::collections::BTreeMap<String, String>,
}

#[cfg(not(target_arch = "wasm32"))]
async fn path_exists_logged(path: &Path) -> bool {
    match tokio::fs::try_exists(path).await {
        Ok(exists) => exists,
        Err(err) => {
            tracing::warn!(error = %err, "failed checking existence at {}", path.display());
            false
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_confined_shard_name(shard_name: &str) -> Result<(), String> {
    let trimmed = shard_name.trim();
    if trimmed.is_empty() {
        return Err("checkpoint shard name in weight_map must not be empty".to_owned());
    }
    for comp in Path::new(trimmed).components() {
        match comp {
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(format!(
                    "unsafe path traversal component in checkpoint shard '{shard_name}'"
                ));
            }
            std::path::Component::Normal(_) | std::path::Component::CurDir => {}
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn find_first_part_file_in_dir(dir: &Path) -> Option<String> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(mut rd) = tokio::fs::read_dir(&cur).await else {
            continue;
        };
        while let Ok(Some(entry)) = rd.next_entry().await {
            let entry_path = entry.path();
            let Ok(meta) = tokio::fs::symlink_metadata(&entry_path).await else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(entry_path);
                continue;
            }
            if let Some(name) = entry.file_name().to_str()
                && name.ends_with(flm_get::constants::PART_SUFFIX)
            {
                let rel = match entry_path.strip_prefix(dir) {
                    Ok(r) => r.to_string_lossy().replace('\\', "/"),
                    Err(_err) => name.to_owned(),
                };
                return Some(rel);
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
async fn dir_has_readable_primary_gguf(dir: &Path) -> Result<bool, String> {
    let mut rd = tokio::fs::read_dir(dir)
        .await
        .map_err(|e| format!("failed reading GGUF directory {}: {e}", dir.display()))?;
    while let Ok(Some(entry)) = rd.next_entry().await {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !flm_get::is_gguf_file(&name)
            || flm_get::is_mmproj_file(&name)
            || lower == flm_get::STRATA_FILE_SKELETON_GGUF
            || lower.starts_with("ple-")
        {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = tokio::fs::metadata(&path).await else {
            continue;
        };
        if !meta.is_file() || meta.len() == 0 {
            continue;
        }
        match tokio::fs::File::open(&path).await {
            Ok(_file) => return Ok(true),
            Err(err) => return Err(format!("unreadable GGUF weight file '{name}': {err}")),
        }
    }
    Ok(false)
}

/// Verifies that a local model directory (`StrataPack`, `SafeTensors`, or `Gguf`) is complete (`L191.A`).
///
/// Ensures all required core files are present, readable, non-empty, and free of `.part` shards.
///
/// # Errors
/// Returns a diagnostic `String` describing the first incomplete `.part` shard or missing/unreadable weight file.
#[cfg(not(target_arch = "wasm32"))]
pub async fn verify_downloaded_model_complete(dir: &Path) -> Result<(), String> {
    const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
    const FILE_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";

    if let Some(rel_part) = find_first_part_file_in_dir(dir).await {
        return Err(format!("incomplete download shard '{rel_part}'"));
    }

    if flm_get::is_strata_pack_dir(dir) {
        return match flm_get::inspect_local_strata_pack(dir) {
            Some(summary) if summary.is_complete() => Ok(()),
            Some(summary) => Err(format!(
                "incomplete Strata pack; missing: {}",
                summary.missing_required.join(", ")
            )),
            None => Err("invalid or unreadable Strata pack directory".to_owned()),
        };
    }

    let has_safetensors_meta = path_exists_logged(&dir.join(FILE_CONFIG_JSON)).await
        || path_exists_logged(&dir.join(FILE_MODEL_SPEC)).await
        || path_exists_logged(&dir.join(FILE_MODEL_SAFETENSORS)).await
        || path_exists_logged(&dir.join(FILE_SAFETENSORS_INDEX)).await;
    if has_safetensors_meta {
        return verify_sharded_index_complete(dir).await;
    }

    if dir_has_readable_primary_gguf(dir).await? {
        Ok(())
    } else {
        Err(
            "directory contains no valid Strata pack, SafeTensors config, or primary GGUF weights"
                .to_owned(),
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
const EXT_SAFETENSORS: &str = "safetensors";
#[cfg(not(target_arch = "wasm32"))]
const EXT_FLMQ: &str = "flmq";
#[cfg(not(target_arch = "wasm32"))]
const EXT_FLM: &str = "flm";
#[cfg(not(target_arch = "wasm32"))]
const EXT_STRX: &str = "strx";
#[cfg(not(target_arch = "wasm32"))]
const FILE_STRATA_ALT_SKELETON_GGUF: &str = "strata_skeleton.gguf";
#[cfg(not(target_arch = "wasm32"))]
const PLE_FILE_PREFIX: &str = "ple-";
#[cfg(not(target_arch = "wasm32"))]
const MANAGED_FILE_SIDECAR_SUFFIXES: [&str; 5] = [
    ".part",
    ".part.meta",
    ".part.pad",
    ".pad",
    ".flm_verified.json",
];

#[cfg(not(target_arch = "wasm32"))]
fn is_recognized_weight_filename(name: &str) -> bool {
    if Path::new(name).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case(EXT_SAFETENSORS)
            || ext.eq_ignore_ascii_case(EXT_FLMQ)
            || ext.eq_ignore_ascii_case(EXT_FLM)
            || ext.eq_ignore_ascii_case(EXT_STRX)
    }) {
        return true;
    }
    if name.eq_ignore_ascii_case(FILE_STRATA_ALT_SKELETON_GGUF) {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    flm_get::is_gguf_file(name)
        && !flm_get::is_mmproj_file(name)
        && lower != flm_get::STRATA_FILE_SKELETON_GGUF
        && !lower.starts_with(PLE_FILE_PREFIX)
}

#[cfg(not(target_arch = "wasm32"))]
async fn dir_has_readable_weight_file(dir: &Path) -> Result<bool, String> {
    let mut rd = tokio::fs::read_dir(dir)
        .await
        .map_err(|err| format!("failed reading model directory {}: {err}", dir.display()))?;
    loop {
        let entry = match rd.next_entry().await {
            Ok(Some(entry)) => entry,
            Ok(None) => break,
            Err(err) => {
                return Err(format!(
                    "failed enumerating model directory {}: {err}",
                    dir.display()
                ));
            }
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !is_recognized_weight_filename(&name) {
            continue;
        }
        let path = entry.path();
        let meta = match tokio::fs::metadata(&path).await {
            Ok(meta) => meta,
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "Skipping unreadable candidate weight entry");
                continue;
            }
        };
        if !meta.is_file() {
            continue;
        }
        match tokio::fs::File::open(&path).await {
            Ok(_file) => return Ok(true),
            Err(err) => return Err(format!("unreadable weight file '{name}': {err}")),
        }
    }
    Ok(false)
}

/// Verifies that a metadata-bearing checkpoint directory has complete, confined weight files.
///
/// Checks `config.json`, `model_spec.json`, `model.safetensors`, or `model.safetensors.index.json`
/// and rejects metadata-only directories (e.g., bare `config.json` with zero weight files), empty
/// `weight_map` manifests, traversal shard paths, and missing shards.
///
/// # Errors
/// Returns a diagnostic `String` describing any unreadable metadata, missing weights, or
/// incomplete/unsafe sharded index manifest.
#[cfg(not(target_arch = "wasm32"))]
pub async fn verify_sharded_index_complete(dir: &Path) -> Result<(), String> {
    const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
    const FILE_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
    const KEY_WEIGHT_MAP: &str = "weight_map";

    let config_path = dir.join(FILE_CONFIG_JSON);
    let spec_path = dir.join(FILE_MODEL_SPEC);
    if path_exists_logged(&config_path).await {
        if let Err(err) = tokio::fs::File::open(&config_path).await {
            return Err(format!("unreadable {FILE_CONFIG_JSON}: {err}"));
        }
    } else if path_exists_logged(&spec_path).await
        && let Err(err) = tokio::fs::File::open(&spec_path).await
    {
        return Err(format!("unreadable {FILE_MODEL_SPEC}: {err}"));
    }

    let single_path = dir.join(FILE_MODEL_SAFETENSORS);
    if path_exists_logged(&single_path).await {
        if let Err(err) = tokio::fs::File::open(&single_path).await {
            return Err(format!("unreadable {FILE_MODEL_SAFETENSORS}: {err}"));
        }
        return Ok(());
    }

    let index_path = dir.join(FILE_SAFETENSORS_INDEX);
    let index_exists = match tokio::fs::try_exists(&index_path).await {
        Ok(exists) => exists,
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed checking safetensors index existence at {}",
                index_path.display()
            );
            false
        }
    };
    if !index_exists {
        if flm_get::is_strata_pack_dir(dir) {
            return match flm_get::inspect_local_strata_pack(dir) {
                Some(summary) if summary.is_complete() => Ok(()),
                Some(summary) => Err(format!(
                    "incomplete Strata pack; missing: {}",
                    summary.missing_required.join(", ")
                )),
                None => Err("invalid or unreadable Strata pack directory".to_owned()),
            };
        }
        if dir_has_readable_weight_file(dir).await? {
            return Ok(());
        }
        return Err(
            "directory contains metadata only with no model weight files (.safetensors, .gguf, .flmq, .flm, or .strx)"
                .to_owned(),
        );
    }

    let bytes = tokio::fs::read(&index_path)
        .await
        .map_err(|e| format!("failed reading {FILE_SAFETENSORS_INDEX}: {e}"))?;
    let parsed: SafetensorsIndexManifest = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed parsing {FILE_SAFETENSORS_INDEX} ({KEY_WEIGHT_MAP}): {e}"))?;
    if parsed.weight_map.is_empty() {
        return Err(format!(
            "{FILE_SAFETENSORS_INDEX} has an empty {KEY_WEIGHT_MAP}"
        ));
    }

    let mut checked_shards = std::collections::HashSet::new();
    for shard_name in parsed.weight_map.values() {
        if checked_shards.insert(shard_name.as_str()) {
            validate_confined_shard_name(shard_name)?;
            let shard_path = dir.join(shard_name);
            let shard_exists = tokio::fs::try_exists(&shard_path)
                .await
                .map_err(|e| format!("failed checking checkpoint shard '{shard_name}': {e}"))?;
            if !shard_exists {
                return Err(format!("missing checkpoint shard '{shard_name}'"));
            }
        }
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn unlink_managed_symlink_safely(
    canon_base: &Path,
    entry: &ModelEntry,
) -> Result<(), ChatError> {
    let ends_with_normal = matches!(
        entry.path.components().next_back(),
        Some(std::path::Component::Normal(_))
    );
    if !ends_with_normal {
        tracing::info!(
            id = %entry.id,
            path = %entry.path.display(),
            base_dir = %canon_base.display(),
            "Unregistering external symlink checkpoint without a normal leaf component"
        );
        return Ok(());
    }
    let Some(parent) = entry.path.parent() else {
        tracing::info!(
            id = %entry.id,
            path = %entry.path.display(),
            base_dir = %canon_base.display(),
            "Unregistering external symlink checkpoint without a managed parent"
        );
        return Ok(());
    };
    let canon_parent = match tokio::fs::canonicalize(parent).await {
        Ok(canon) => canon,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(ChatError::from(err)),
    };
    if !canon_parent.starts_with(canon_base) {
        tracing::info!(
            id = %entry.id,
            path = %entry.path.display(),
            base_dir = %canon_base.display(),
            "Unregistering external symlink checkpoint outside catalogue base_dir without unlinking"
        );
        return Ok(());
    }
    if let Err(err) = tokio::fs::remove_file(&entry.path).await
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(ChatError::from(err));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn remove_managed_file_sidecars(canon_base: &Path, canon_entry: &Path) {
    let Some(parent) = canon_entry.parent() else {
        return;
    };
    if !parent.starts_with(canon_base) {
        return;
    }
    let Some(file_name) = canon_entry.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    for suffix in MANAGED_FILE_SIDECAR_SUFFIXES {
        let sidecar = parent.join(format!("{file_name}{suffix}"));
        match tokio::fs::symlink_metadata(&sidecar).await {
            Ok(sm) if sm.is_file() || sm.file_type().is_symlink() => {
                if let Err(err) = tokio::fs::remove_file(&sidecar).await
                    && err.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        path = %sidecar.display(),
                        error = %err,
                        "Failed removing adjacent checkpoint sidecar"
                    );
                }
            }
            Ok(_dir_meta) => {
                tracing::trace!(
                    path = %sidecar.display(),
                    "Skipping non-file adjacent sidecar directory"
                );
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                tracing::warn!(
                    path = %sidecar.display(),
                    error = %err,
                    "Failed inspecting adjacent checkpoint sidecar"
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) async fn delete_entry_on_disk_safely(
    base_dir: &Path,
    entry: &ModelEntry,
) -> Result<(), ChatError> {
    let meta = match tokio::fs::symlink_metadata(&entry.path).await {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(ChatError::from(err)),
    };

    let canon_base = match tokio::fs::canonicalize(base_dir).await {
        Ok(canon) => canon,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            tracing::info!(
                id = %entry.id,
                path = %entry.path.display(),
                base_dir = %base_dir.display(),
                "Catalogue base_dir does not exist; unregistering unmanaged external checkpoint without deleting files on disk"
            );
            return Ok(());
        }
        Err(err) => return Err(ChatError::from(err)),
    };

    if meta.file_type().is_symlink() {
        return unlink_managed_symlink_safely(&canon_base, entry).await;
    }

    let canon_entry = match tokio::fs::canonicalize(&entry.path).await {
        Ok(canon) => canon,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(ChatError::from(err)),
    };
    if canon_entry == canon_base {
        tracing::warn!(
            id = %entry.id,
            path = %canon_entry.display(),
            "Refusing to delete catalogue base directory itself"
        );
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "refusing to delete catalogue base directory '{}'",
                canon_base.display()
            ),
        });
    }
    if !canon_entry.starts_with(&canon_base) {
        tracing::info!(
            id = %entry.id,
            path = %canon_entry.display(),
            base_dir = %canon_base.display(),
            "Unregistering unmanaged external checkpoint outside catalogue base_dir without deleting files on disk"
        );
        return Ok(());
    }

    if meta.is_dir() {
        if let Err(err) = tokio::fs::remove_dir_all(&canon_entry).await
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(ChatError::from(err));
        }
    } else if meta.is_file() {
        if let Err(err) = tokio::fs::remove_file(&canon_entry).await
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(ChatError::from(err));
        }
        remove_managed_file_sidecars(&canon_base, &canon_entry).await;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn try_load_spec_file(path: &Path) -> Option<ModelSpec> {
    let exists = match tokio::fs::try_exists(path).await {
        Ok(exists) => exists,
        Err(err) => {
            tracing::warn!(
                "Failed checking spec existence at {}: {err:?}",
                path.display()
            );
            false
        }
    };
    if !exists {
        return None;
    }

    let bytes = match tokio::fs::read(path).await {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!("Failed reading spec file at {}: {err:?}", path.display());
            return None;
        }
    };

    match serde_json::from_slice::<ModelSpec>(&bytes) {
        Ok(spec) => Some(spec),
        Err(err) => {
            tracing::warn!("Failed parsing ModelSpec from {}: {err:?}", path.display());
            None
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn try_load_spec_from_config_json(path: &Path) -> Option<ModelSpec> {
    if !path_exists_logged(path).await {
        return None;
    }
    let bytes = match tokio::fs::read(path).await {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!("Failed reading config file at {}: {err:?}", path.display());
            return None;
        }
    };
    let json = match serde_json::from_slice::<serde_json::Value>(&bytes) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!("Failed parsing JSON from {}: {err:?}", path.display());
            return None;
        }
    };
    #[cfg(feature = "local-inference")]
    {
        let arch = match flm_engine::ArchRegistry::resolve(None, &json) {
            Ok(a) => a,
            Err(err) => {
                tracing::debug!(
                    "ArchRegistry::resolve did not match {}: {err:?}",
                    path.display()
                );
                return None;
            }
        };
        match arch.spec(&json) {
            Ok(spec) => Some(spec),
            Err(err) => {
                tracing::warn!("Failed deriving ModelSpec from {}: {err:?}", path.display());
                None
            }
        }
    }
    #[cfg(not(feature = "local-inference"))]
    {
        tracing::debug!(
            path = %path.display(),
            has_model_type = json.get("model_type").is_some(),
            "skipping local ArchRegistry::resolve because `local-inference` feature is disabled"
        );
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) async fn load_model_spec(dir: &Path) -> Option<ModelSpec> {
    if let Some(spec) = try_load_spec_file(&dir.join(FILE_MODEL_SPEC)).await {
        return Some(spec);
    }
    try_load_spec_from_config_json(&dir.join(FILE_CONFIG_JSON)).await
}

/// Downloads a model repository from Hugging Face or a compatible hub provider into `base_dir`,
/// returning the inspected [`ModelEntry`].
///
/// Thin wrapper around [`download_model_to_dir_with_client`] using the environment-derived
/// [`flm_get::HubClient`] and a cancellation token that never fires.
///
/// # Errors
/// Returns [`ChatError`] if repository parsing, download, or directory inspection fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn download_model_to_dir(
    base_dir: &Path,
    id_or_url: &str,
    on_progress: impl FnMut(flm_get::HubDownloadProgress),
) -> Result<ModelEntry, ChatError> {
    download_model_to_dir_with_client(
        &flm_get::HubClient::new(),
        base_dir,
        id_or_url,
        flm_get::DownloadCancel::never(),
        on_progress,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
const URI_PREFIX_OLLAMA: &str = "ollama://";

/// Downloads a model repository with an explicit client and cancellation token (`L84.D.1`, `L84.D.2`).
///
/// `client` carries the `[hub]` / CLI / FFI overrides; the cooperative
/// [`flm_get::DownloadCancel`] token reaches the per-file transfer loop of `flm-get`.
///
/// # Errors
/// Returns [`ChatError::Cancelled`] (keyed by `id_or_url`) when `cancel` fired, otherwise
/// [`ChatError`] if repository parsing, download, or directory inspection fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn download_model_to_dir_with_client(
    client: &flm_get::HubClient,
    base_dir: &Path,
    id_or_url: &str,
    cancel: flm_get::DownloadCancel,
    on_progress: impl FnMut(flm_get::HubDownloadProgress),
) -> Result<ModelEntry, ChatError> {
    if id_or_url.trim().starts_with(URI_PREFIX_OLLAMA) {
        let uri = flm_get::ModelSourceUri::parse(id_or_url)?;
        let model_ref = flm_get::OllamaModelRef::from_uri(&uri)?;
        let folder_name = model_ref.local_dir_name();
        let target_dir = base_dir.join(&folder_name);
        let opts = flm_get::OllamaPullOptions::default().with_cancel(cancel);
        let pulled = flm_get::ollama::pull_ollama_model_with_progress(
            client,
            &uri,
            &target_dir,
            &opts,
            on_progress,
        )
        .await
        .map_err(|err| {
            if err.is_cancelled() {
                ChatError::Cancelled {
                    turn: crate::types::TurnId::new(id_or_url),
                }
            } else {
                ChatError::from(err)
            }
        })?;
        tracing::info!(
            folder = %folder_name,
            layers = pulled.layers.len(),
            bytes = pulled.bytes_downloaded,
            "Pulled Ollama model into catalogue"
        );
        return inspect_model_directory(&folder_name, &target_dir).await;
    }

    let (source, requested_quant) = flm_get::hub::split_hf_source_and_quant(id_or_url)?;
    let is_short_alias = !id_or_url.contains('/') && !id_or_url.contains(':');
    let folder_override = if is_short_alias {
        Some(id_or_url)
    } else {
        None
    };

    let (downloaded_dir, selected_gguf) = client
        .download_model_with_quant_cancel(
            &source,
            requested_quant.as_deref(),
            base_dir,
            folder_override,
            cancel,
            on_progress,
        )
        .await
        .map_err(|err| {
            if err.is_cancelled() {
                ChatError::Cancelled {
                    turn: crate::types::TurnId::new(id_or_url),
                }
            } else {
                ChatError::from(err)
            }
        })?;
    if let Some(selected) = selected_gguf {
        tracing::info!(
            repo = %source.repo_id,
            quant = %selected.quant_tag,
            files = selected.model_files.len(),
            "Downloaded selected GGUF quantization for catalogue"
        );
    }

    let dir_name = match downloaded_dir.file_name().and_then(|s| s.to_str()) {
        Some(name) => name,
        None => source.repo_id.folder_name(),
    };
    inspect_model_directory(dir_name, &downloaded_dir).await
}

/// Downloads a model repository (wasm32 fallback).
///
/// # Errors
/// Always returns [`ChatError::Io`] on wasm32.
#[cfg(target_arch = "wasm32")]
pub async fn download_model_to_dir<P>(
    _base_dir: &Path,
    _id_or_url: &str,
    _on_progress: impl FnMut(P),
) -> Result<ModelEntry, ChatError> {
    Err(ChatError::Io {
        details: "Direct filesystem model download is unsupported on wasm32; use flm-web OPFS"
            .to_owned(),
    })
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    const TEST_SINGLE_SAFETENSORS_FILE: &str = "model.safetensors";
    const TEST_SINGLE_SAFETENSORS_BYTES: &[u8] = b"dummy-safetensors-payload";
    const TEST_CONFIG_JSON_BYTES: &[u8] = b"{\"model_type\":\"qwen3_5\"}";

    #[tokio::test]
    async fn test_verify_sharded_index_complete_accepts_single_file_and_rejects_unreadable_config()
    {
        let temp_dir =
            std::env::temp_dir().join(format!("flm_catalogue_test_{}", std::process::id()));
        if temp_dir.exists()
            && let Err(err) = tokio::fs::remove_dir_all(&temp_dir).await
        {
            panic!("failed to clean existing test dir: {err}");
        }
        if let Err(err) = tokio::fs::create_dir_all(&temp_dir).await {
            panic!("failed to create test dir: {err}");
        }

        let single_weights = temp_dir.join(TEST_SINGLE_SAFETENSORS_FILE);
        if let Err(err) = tokio::fs::write(&single_weights, TEST_SINGLE_SAFETENSORS_BYTES).await {
            panic!("failed to write single weights: {err}");
        }
        let config_path = temp_dir.join(FILE_CONFIG_JSON);
        if let Err(err) = tokio::fs::write(&config_path, TEST_CONFIG_JSON_BYTES).await {
            panic!("failed to write config.json: {err}");
        }

        assert!(
            verify_sharded_index_complete(&temp_dir).await.is_ok(),
            "readable config.json + non-empty model.safetensors should verify complete"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(err) =
                std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o000))
            {
                panic!("failed to chmod 000 config.json: {err}");
            }
            let is_complete = verify_sharded_index_complete(&temp_dir).await;
            if let Err(err) =
                std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o644))
            {
                panic!("failed to restore chmod 644 config.json: {err}");
            }
            assert!(
                is_complete.is_err(),
                "unreadable config.json (mode 000, matching SELinux/DAC denial) must return Err"
            );
        }

        if let Err(err) = tokio::fs::remove_dir_all(&temp_dir).await {
            panic!("failed to clean up test dir: {err}");
        }
    }

    #[tokio::test]
    async fn test_scan_ignores_session_spill_and_empty_dirs_while_keeping_models() {
        const TEST_SESSION_SPILL_DIR_NAME: &str = "session_spill";
        let root_dir =
            std::env::temp_dir().join(format!("flm_catalogue_spill_test_{}", std::process::id()));
        if root_dir.exists()
            && let Err(err) = tokio::fs::remove_dir_all(&root_dir).await
        {
            panic!("failed to clean existing root_dir: {err}");
        }
        let models_dir = root_dir.join(DIR_MODELS);
        if let Err(err) = tokio::fs::create_dir_all(&models_dir).await {
            panic!("failed to create models_dir: {err}");
        }

        let spill_dir = models_dir.join(TEST_SESSION_SPILL_DIR_NAME);
        let empty_dir = models_dir.join("unrelated_empty_dir");
        let ready_dir = models_dir.join("edge0-8b");
        let failed_dir = models_dir.join("broken-model");
        for d in [&spill_dir, &empty_dir, &ready_dir, &failed_dir] {
            if let Err(err) = tokio::fs::create_dir_all(d).await {
                panic!("failed to create dir {}: {err}", d.display());
            }
        }
        if let Err(err) =
            tokio::fs::write(ready_dir.join(FILE_CONFIG_JSON), TEST_CONFIG_JSON_BYTES).await
        {
            panic!("failed to write config.json: {err}");
        }
        if let Err(err) = tokio::fs::write(
            ready_dir.join(TEST_SINGLE_SAFETENSORS_FILE),
            TEST_SINGLE_SAFETENSORS_BYTES,
        )
        .await
        {
            panic!("failed to write model.safetensors: {err}");
        }
        if let Err(err) = tokio::fs::write(failed_dir.join(FILE_FAILED_MARKER), b"disk full").await
        {
            panic!("failed to write .failed marker: {err}");
        }

        let mut catalogue = ModelCatalogue::new(&models_dir);
        let scanned = match catalogue.scan().await {
            Ok(list) => list,
            Err(err) => panic!("catalogue scan failed: {err}"),
        };

        let ids: Vec<&str> = scanned.iter().map(|e| e.id.as_str()).collect();
        assert!(
            !ids.contains(&TEST_SESSION_SPILL_DIR_NAME),
            "session spill directory must never appear in scanned model catalogue: {ids:?}"
        );
        assert!(
            !ids.contains(&"unrelated_empty_dir"),
            "unrelated empty directories without model markers must be skipped: {ids:?}"
        );
        assert!(
            !spill_dir.exists(),
            "empty session_spill directory inside models/ should be cleaned up automatically"
        );
        assert!(ids.contains(&"edge0-8b"));
        assert!(ids.contains(&"broken-model"));

        if let Err(err) = tokio::fs::remove_dir_all(&root_dir).await {
            panic!("failed to clean up root_dir: {err}");
        }
    }

    #[tokio::test]
    async fn test_verify_sharded_index_complete_rejects_parent_and_root_traversal() {
        let temp_dir = std::env::temp_dir().join(format!(
            "flm_catalogue_traversal_test_{}",
            std::process::id()
        ));
        if temp_dir.exists()
            && let Err(err) = tokio::fs::remove_dir_all(&temp_dir).await
        {
            panic!("failed to clean existing traversal test dir: {err}");
        }
        if let Err(err) = tokio::fs::create_dir_all(&temp_dir).await {
            panic!("failed to create traversal test dir: {err}");
        }

        let index_path = temp_dir.join("model.safetensors.index.json");
        let parent_traversal_manifest =
            br#"{"weight_map":{"model.embed_tokens.weight":"../escaped.safetensors"}}"#;
        if let Err(err) = tokio::fs::write(&index_path, parent_traversal_manifest).await {
            panic!("failed writing traversal index: {err}");
        }
        let err_msg = verify_sharded_index_complete(&temp_dir)
            .await
            .expect_err("must reject ../ shard traversal");
        assert!(
            err_msg.contains("unsafe path traversal"),
            "unexpected error for ../ traversal: {err_msg}"
        );

        let root_traversal_manifest =
            br#"{"weight_map":{"model.embed_tokens.weight":"/etc/passwd"}}"#;
        if let Err(err) = tokio::fs::write(&index_path, root_traversal_manifest).await {
            panic!("failed writing root traversal index: {err}");
        }
        let root_err = verify_sharded_index_complete(&temp_dir)
            .await
            .expect_err("must reject absolute path shard traversal");
        assert!(
            root_err.contains("unsafe path traversal"),
            "unexpected error for root traversal: {root_err}"
        );

        if let Err(err) = tokio::fs::remove_dir_all(&temp_dir).await {
            panic!("failed to clean up traversal test dir: {err}");
        }
    }

    #[tokio::test]
    async fn test_gate_r_p1_2_scan_discovers_gguf_dir_and_top_level_gguf_file_ignoring_mmproj() {
        let root_dir = std::env::temp_dir().join(format!(
            "flm_catalogue_gguf_scan_test_{}",
            std::process::id()
        ));
        if root_dir.exists()
            && let Err(err) = tokio::fs::remove_dir_all(&root_dir).await
        {
            panic!("failed cleaning existing gguf scan test dir: {err}");
        }
        let models_dir = root_dir.join(DIR_MODELS);
        if let Err(err) = tokio::fs::create_dir_all(&models_dir).await {
            panic!("failed creating models_dir: {err}");
        }

        // 1. Directory with non-mmproj .gguf file and no config.json
        let gguf_dir = models_dir.join("stories15m-gguf-dir");
        if let Err(err) = tokio::fs::create_dir_all(&gguf_dir).await {
            panic!("failed creating gguf_dir: {err}");
        }
        if let Err(err) =
            tokio::fs::write(gguf_dir.join("stories15M-q4_0.gguf"), b"GGUF-dummy-weights").await
        {
            panic!("failed writing gguf_dir weights: {err}");
        }

        // 2. Directory with ONLY mmproj .gguf file must be skipped
        let mmproj_dir = models_dir.join("mmproj-only-dir");
        if let Err(err) = tokio::fs::create_dir_all(&mmproj_dir).await {
            panic!("failed creating mmproj_dir: {err}");
        }
        if let Err(err) = tokio::fs::write(
            mmproj_dir.join("mmproj-model-f16.gguf"),
            b"GGUF-mmproj-only",
        )
        .await
        {
            panic!("failed writing mmproj_dir file: {err}");
        }

        // 3. Top-level <slug>.gguf file (case-insensitive extension) -> Ready, while top-level mmproj is skipped
        let top_gguf = models_dir.join("standalone-q4.GGUF");
        if let Err(err) = tokio::fs::write(&top_gguf, b"GGUF-standalone-weights").await {
            panic!("failed writing standalone-q4.GGUF: {err}");
        }
        if let Err(err) = tokio::fs::write(
            models_dir.join("Qwen2-VL-mmproj-f16.gguf"),
            b"GGUF-top-mmproj",
        )
        .await
        {
            panic!("failed writing top-level mmproj: {err}");
        }

        let mut catalogue = ModelCatalogue::new(&models_dir);
        let scanned = match catalogue.scan().await {
            Ok(list) => list,
            Err(err) => panic!("catalogue scan failed: {err}"),
        };
        let ids: Vec<&str> = scanned.iter().map(|e| e.id.as_str()).collect();
        assert!(
            ids.contains(&"stories15m-gguf-dir"),
            "GGUF directory without config.json must be discovered by scan: {ids:?}"
        );
        assert!(
            ids.contains(&"standalone-q4"),
            "top-level <slug>.gguf must be discovered with slug id `standalone-q4`: {ids:?}"
        );
        assert!(
            !ids.contains(&"mmproj-only-dir"),
            "directory containing only mmproj .gguf must be ignored: {ids:?}"
        );
        assert!(
            !ids.iter()
                .any(|id| id.to_ascii_lowercase().contains("mmproj")),
            "top-level mmproj .gguf must never be registered as a language model: {ids:?}"
        );
        assert!(catalogue.get_status("stories15m-gguf-dir").is_ready());
        assert!(catalogue.get_status("standalone-q4").is_ready());
        assert!(catalogue.get_status("standalone-q4.GGUF").is_ready());

        if let Err(err) = tokio::fs::remove_dir_all(&root_dir).await {
            panic!("failed cleaning gguf scan test dir: {err}");
        }
    }

    #[derive(Debug)]
    struct MockOllamaTransport {
        responses: std::collections::HashMap<String, Vec<u8>>,
    }

    impl flm_get::HubTransport for MockOllamaTransport {
        fn get_json<'a>(
            &'a self,
            url: &'a str,
            _auth: Option<&'a flm_get::HubToken>,
        ) -> flm_get::BoxFuture<'a, flm_get::Result<Vec<u8>>> {
            let body = self.responses.get(url).cloned();
            Box::pin(async move {
                body.ok_or_else(|| flm_get::HubError::Http {
                    url: url.to_owned(),
                    status: 404,
                    message: "not found".to_owned(),
                })
            })
        }

        fn get_range_streaming<'a>(
            &'a self,
            url: &'a str,
            _req: &'a flm_get::RangeRequestHeaders,
            _auth: Option<&'a flm_get::HubToken>,
            sink: flm_get::ChunkSink<'a>,
        ) -> flm_get::BoxFuture<'a, flm_get::Result<flm_get::RangeResponseMeta>> {
            let body = self.responses.get(url).cloned();
            Box::pin(async move {
                let bytes = body.ok_or_else(|| flm_get::HubError::Http {
                    url: url.to_owned(),
                    status: 404,
                    message: "not found".to_owned(),
                })?;
                let half = bytes.len().div_euclid(2).max(1);
                for chunk in bytes.chunks(half) {
                    sink(chunk)?;
                }
                let total = u64::try_from(bytes.len()).map_err(|err| {
                    flm_get::HubError::InvalidManifest {
                        reason: err.to_string(),
                    }
                })?;
                Ok(flm_get::RangeResponseMeta {
                    status: flm_get::RangeStatus::Ok200,
                    etag: None,
                    content_range_total: Some(total),
                })
            })
        }
    }

    #[tokio::test]
    async fn test_download_model_to_dir_ollama_preserves_tags_and_emits_progress_events() {
        let small_tag_bytes = b"GGUF\x03\x00\x00\x00GEMMA4_E4B_PAYLOAD".to_vec();
        let large_tag_bytes = b"GGUF\x03\x00\x00\x00GEMMA4_26B_PAYLOAD".to_vec();
        let small_tag_sha = flm_get::compute_sha256_hex(&small_tag_bytes);
        let large_tag_sha = flm_get::compute_sha256_hex(&large_tag_bytes);
        let small_tag_digest = format!("sha256:{small_tag_sha}");
        let large_tag_digest = format!("sha256:{large_tag_sha}");

        let make_manifest = |digest: &str, size: usize| -> Vec<u8> {
            let manifest = flm_get::OllamaManifest {
                schema_version: 2,
                media_type: Some("application/vnd.docker.distribution.manifest.v2+json".to_owned()),
                config: None,
                layers: vec![flm_get::OllamaLayerDescriptor {
                    media_type: flm_get::OllamaLayerKind::Model.media_type().to_owned(),
                    digest: digest.to_owned(),
                    size: u64::try_from(size).expect("size fits u64"),
                    from: None,
                }],
            };
            serde_json::to_vec(&manifest).expect("serialize ollama manifest")
        };

        let mut responses = std::collections::HashMap::new();
        responses.insert(
            "http://127.0.0.1:11434/v2/library/gemma4/manifests/e4b".to_owned(),
            make_manifest(&small_tag_digest, small_tag_bytes.len()),
        );
        responses.insert(
            format!("http://127.0.0.1:11434/v2/library/gemma4/blobs/{small_tag_digest}"),
            small_tag_bytes.clone(),
        );
        responses.insert(
            "http://127.0.0.1:11434/v2/library/gemma4/manifests/26b".to_owned(),
            make_manifest(&large_tag_digest, large_tag_bytes.len()),
        );
        responses.insert(
            format!("http://127.0.0.1:11434/v2/library/gemma4/blobs/{large_tag_digest}"),
            large_tag_bytes.clone(),
        );
        responses.insert(
            "http://127.0.0.1:11434/v2/library/gemma4/manifests/latest".to_owned(),
            make_manifest(&small_tag_digest, small_tag_bytes.len()),
        );

        let transport = std::sync::Arc::new(MockOllamaTransport { responses });
        let client = flm_get::HubClient::with_transport(
            flm_get::HubClientConfig::default()
                .with_endpoint("http://127.0.0.1:11434")
                .expect("endpoint"),
            transport,
        );

        let base_dir = std::env::temp_dir().join(format!(
            "flm_catalogue_ollama_tag_test_{}",
            std::process::id()
        ));
        if base_dir.exists() {
            tokio::fs::remove_dir_all(&base_dir)
                .await
                .expect("clean old test dir");
        }
        tokio::fs::create_dir_all(&base_dir)
            .await
            .expect("create base dir");

        let mut e4b_events = Vec::new();
        let small_tag_entry = download_model_to_dir_with_client(
            &client,
            &base_dir,
            "ollama://gemma4:e4b",
            flm_get::DownloadCancel::never(),
            |evt| e4b_events.push(evt),
        )
        .await
        .expect("pull ollama://gemma4:e4b");
        assert_eq!(small_tag_entry.id, "ollama_gemma4_e4b");
        assert_eq!(small_tag_entry.path, base_dir.join("ollama_gemma4_e4b"));
        assert!(small_tag_entry.status.is_ready());
        assert!(
            e4b_events
                .iter()
                .any(|e| matches!(e, flm_get::HubDownloadProgress::FetchingManifest { .. })),
            "ollama pull must emit FetchingManifest, got: {e4b_events:?}"
        );
        assert!(
            e4b_events
                .iter()
                .any(|e| matches!(e, flm_get::HubDownloadProgress::Downloading { .. })),
            "ollama pull must emit Downloading progress, got: {e4b_events:?}"
        );
        assert!(
            e4b_events
                .iter()
                .any(|e| matches!(e, flm_get::HubDownloadProgress::Ready { .. })),
            "ollama pull must emit Ready, got: {e4b_events:?}"
        );

        let large_tag_entry = download_model_to_dir_with_client(
            &client,
            &base_dir,
            "ollama://gemma4:26b",
            flm_get::DownloadCancel::never(),
            |_evt| {},
        )
        .await
        .expect("pull ollama://gemma4:26b");
        assert_eq!(large_tag_entry.id, "ollama_gemma4_26b");
        assert_eq!(large_tag_entry.path, base_dir.join("ollama_gemma4_26b"));

        let default_tag_entry = download_model_to_dir_with_client(
            &client,
            &base_dir,
            "ollama://gemma4:latest",
            flm_get::DownloadCancel::never(),
            |_evt| {},
        )
        .await
        .expect("pull ollama://gemma4:latest");
        assert_eq!(default_tag_entry.id, "ollama_gemma4");
        assert_eq!(default_tag_entry.path, base_dir.join("ollama_gemma4"));

        // Verify distinct payloads on disk (zero collision between :e4b and :26b)
        assert_eq!(
            std::fs::read(small_tag_entry.path.join("model.gguf")).expect("read e4b model.gguf"),
            small_tag_bytes
        );
        assert_eq!(
            std::fs::read(large_tag_entry.path.join("model.gguf")).expect("read 26b model.gguf"),
            large_tag_bytes
        );

        tokio::fs::remove_dir_all(&base_dir)
            .await
            .expect("cleanup ollama test dir");
    }
}
