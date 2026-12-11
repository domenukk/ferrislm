//! Unlocked filesystem directory walking and checkpoint inspection helpers for [`super::ModelCatalogue`].

use std::path::Path;

use super::{
    CatalogueScanScope, FILE_CONFIG_JSON, FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER,
    FILE_MODEL_SPEC, FILE_REPACKING_MARKER, ModelCatalogue, ModelEntry, ModelStatus,
    calculate_dir_disk_usage, candidate_model_roots, has_valid_model_config, load_model_spec,
    verify_downloaded_model_complete,
};
use crate::error::ChatError;

const FILE_FIXTURE_MANIFEST: &str = "fixture_manifest.json";
const MMPROJ_MARKER: &str = "mmproj";

fn is_non_mmproj_gguf_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(super::EXT_GGUF))
        && !lower.contains(MMPROJ_MARKER)
        && lower != flm_get::STRATA_FILE_SKELETON_GGUF
        && !lower.starts_with("ple-")
}

fn is_ignored_catalogue_dir_name(dir_name: &str) -> bool {
    const IGNORED_NAMES: [&str; 4] = [
        flm_runtime::SESSION_SPILL_DIR_NAME,
        flm_runtime::DEFAULT_TEMP_SPILL_DIR_NAME,
        "attachments",
        "tmp",
    ];
    dir_name.starts_with('.') || IGNORED_NAMES.contains(&dir_name)
}

async fn cleanup_stale_spill_dir_if_empty(path: &Path) {
    if let Some(name) = path.file_name().and_then(|s| s.to_str())
        && (name == flm_runtime::SESSION_SPILL_DIR_NAME
            || name == flm_runtime::DEFAULT_TEMP_SPILL_DIR_NAME)
        && let Err(err) = tokio::fs::remove_dir(path).await
    {
        tracing::debug!(path = %path.display(), error = %err, "Leaving non-empty spill directory untouched");
    }
}

async fn has_any_model_artefact_or_marker(dir: &Path) -> bool {
    const CANDIDATE_FILES: [&str; 9] = [
        FILE_CONFIG_JSON,
        FILE_MODEL_SPEC,
        FILE_DOWNLOADING_MARKER,
        FILE_REPACKING_MARKER,
        FILE_FAILED_MARKER,
        "model.safetensors",
        "model.safetensors.index.json",
        flm_get::STRATA_FILE_EXPERTS_BIN,
        flm_get::STRATA_FILE_INDEX_TXT,
    ];
    if flm_get::is_strata_pack_dir(dir) {
        return true;
    }
    for file in CANDIDATE_FILES {
        if matches!(tokio::fs::try_exists(dir.join(file)).await, Ok(true)) {
            return true;
        }
    }
    let Ok(mut reader) = tokio::fs::read_dir(dir).await else {
        return false;
    };
    while let Ok(Some(entry)) = reader.next_entry().await {
        if let Some(name) = entry.file_name().to_str()
            && (Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                || name.ends_with(flm_get::constants::PART_SUFFIX)
                || (entry.path().is_file() && is_non_mmproj_gguf_filename(name)))
        {
            return true;
        }
    }
    false
}

async fn inspect_gguf_model_file(id: &str, file_path: &Path) -> Result<ModelEntry, ChatError> {
    let disk_usage_bytes = calculate_dir_disk_usage(file_path).await?;
    let (status, status_message) = match tokio::fs::File::open(file_path).await {
        Err(err) => (
            ModelStatus::Failed,
            Some(format!("unreadable GGUF weight file: {err}")),
        ),
        Ok(file) => {
            drop(file);
            if disk_usage_bytes > 0 {
                (ModelStatus::Ready, None)
            } else {
                (
                    ModelStatus::Failed,
                    Some("empty GGUF weight file".to_owned()),
                )
            }
        }
    };
    Ok(ModelEntry {
        id: id.to_owned(),
        path: file_path.to_path_buf(),
        status,
        disk_usage_bytes,
        spec: None,
        status_message,
    })
}

async fn read_optional_marker_content(path: &Path) -> Option<String> {
    let exists = match tokio::fs::try_exists(path).await {
        Ok(exists) => exists,
        Err(err) => {
            tracing::warn!(
                "Failed checking marker existence at {}: {err:?}",
                path.display()
            );
            false
        }
    };
    if exists {
        match tokio::fs::read_to_string(path).await {
            Ok(s) => Some(s.trim().to_owned()),
            Err(err) => {
                tracing::warn!(
                    "Failed reading marker content at {}: {err:?}",
                    path.display()
                );
                None
            }
        }
    } else {
        None
    }
}

pub(super) async fn inspect_model_directory(id: &str, dir: &Path) -> Result<ModelEntry, ChatError> {
    let disk_usage_bytes = calculate_dir_disk_usage(dir).await?;
    for (marker, status) in [
        (FILE_FAILED_MARKER, ModelStatus::Failed),
        (FILE_DOWNLOADING_MARKER, ModelStatus::Downloading),
        (FILE_REPACKING_MARKER, ModelStatus::Repacking),
    ] {
        if let Some(msg) = read_optional_marker_content(&dir.join(marker)).await {
            return Ok(ModelEntry {
                id: id.to_owned(),
                path: dir.to_path_buf(),
                status,
                disk_usage_bytes,
                spec: None,
                status_message: Some(msg),
            });
        }
    }

    let spec = load_model_spec(dir).await;
    let (status, status_message) =
        if let Err(missing_msg) = verify_downloaded_model_complete(dir).await {
            (ModelStatus::Failed, Some(missing_msg))
        } else if spec.is_some() || disk_usage_bytes > 0 {
            (ModelStatus::Ready, None)
        } else {
            (
                ModelStatus::Failed,
                Some("empty model directory without weights or specification".to_owned()),
            )
        };

    Ok(ModelEntry {
        id: id.to_owned(),
        path: dir.to_path_buf(),
        status,
        disk_usage_bytes,
        spec,
        status_message,
    })
}

impl ModelCatalogue {
    /// Walks model roots on disk without borrowing [`ModelCatalogue`] so callers can run
    /// directory scans outside any `RwLock` write guard.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if directory scanning fails.
    pub async fn scan_directory_entries(
        base_dir: &Path,
        scan_scope: CatalogueScanScope,
    ) -> Result<Vec<ModelEntry>, ChatError> {
        let mut candidate_roots = vec![base_dir.to_path_buf()];
        if let Some(parent) = base_dir.parent() {
            candidate_roots.push(parent.to_path_buf());
        }
        if scan_scope == CatalogueScanScope::SharedHostRoots {
            for shared_root in candidate_model_roots(base_dir) {
                if !candidate_roots.contains(&shared_root) {
                    candidate_roots.push(shared_root);
                }
            }
            #[cfg(any(target_os = "android", target_os = "linux"))]
            {
                const FALLBACK_ANDROID_TMP_MODELS: &str = "/data/local/tmp/models";
                const FALLBACK_ANDROID_TMPFS_MODELS: &str = "/data/local/tmp/models_tmpfs";
                const FALLBACK_ANDROID_EXT_MODELS: &str =
                    "/sdcard/Android/data/com.ferrislm.app/files/models";
                for android_root in [
                    FALLBACK_ANDROID_TMP_MODELS,
                    FALLBACK_ANDROID_TMPFS_MODELS,
                    FALLBACK_ANDROID_EXT_MODELS,
                ] {
                    let p = std::path::PathBuf::from(android_root);
                    if !candidate_roots.contains(&p) {
                        candidate_roots.push(p);
                    }
                }
            }
        }

        let mut scanned_entries = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();

        for root in candidate_roots {
            let exists = match tokio::fs::try_exists(&root).await {
                Ok(exists) => exists,
                Err(err) => {
                    tracing::debug!(
                        "Skipping inaccessible model root {}: {err:?}",
                        root.display()
                    );
                    false
                }
            };
            if !exists {
                continue;
            }
            let mut reader = match tokio::fs::read_dir(&root).await {
                Ok(r) => r,
                Err(err) => {
                    tracing::debug!("Skipping unreadable model root {}: {err}", root.display());
                    continue;
                }
            };

            while let Ok(Some(entry)) = reader.next_entry().await {
                let path = entry.path();
                if path == base_dir {
                    continue;
                }
                if path.is_dir()
                    && let Some(dir_name) = path.file_name().and_then(|s| s.to_str())
                    && !seen_ids.contains(dir_name)
                {
                    if is_ignored_catalogue_dir_name(dir_name) {
                        if root == base_dir {
                            cleanup_stale_spill_dir_if_empty(&path).await;
                        }
                        continue;
                    }
                    if root != base_dir {
                        if path.join(FILE_FIXTURE_MANIFEST).is_file() {
                            tracing::debug!(path = %path.display(), "Skipping synthetic test fixture directory in fallback model root");
                            continue;
                        }
                        let is_parent_root = Some(root.as_path()) == base_dir.parent();
                        let fallback_valid = has_valid_model_config(&path)
                            || flm_get::is_strata_pack_dir(&path)
                            || (!is_parent_root
                                && flm_get::CheckpointPackKind::from_local_path(&path)
                                    == Some(flm_get::CheckpointPackKind::Gguf));
                        if !fallback_valid {
                            tracing::debug!(path = %path.display(), "Skipping fallback directory without model config or pack markers");
                            continue;
                        }
                    }
                    if root == base_dir && !has_any_model_artefact_or_marker(&path).await {
                        tracing::debug!(path = %path.display(), "Skipping non-model directory without weights, config, or lifecycle markers");
                        continue;
                    }
                    match inspect_model_directory(dir_name, &path).await {
                        Ok(model_entry) => {
                            if seen_ids.insert(dir_name.to_owned()) {
                                scanned_entries.push(model_entry);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(path = %path.display(), error = %err, "Skipping non-model directory");
                        }
                    }
                } else if path.is_file()
                    && Some(root.as_path()) != base_dir.parent()
                    && let Some(file_name) = path.file_name().and_then(|s| s.to_str())
                    && !file_name.starts_with('.')
                    && is_non_mmproj_gguf_filename(file_name)
                    && let Some(slug) = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                    && !seen_ids.contains(slug)
                {
                    match inspect_gguf_model_file(slug, &path).await {
                        Ok(model_entry) => {
                            if seen_ids.insert(slug.to_owned()) {
                                scanned_entries.push(model_entry);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(path = %path.display(), error = %err, "Skipping unreadable GGUF model file");
                        }
                    }
                }
            }
        }
        Ok(scanned_entries)
    }
}
