//! OPFS Cached models registry, manifest persistence, and verification helpers for `HuggingFace` Hub (`L66.5`).

use std::collections::BTreeSet;

use sha2::{Digest, Sha256};

use super::{
    client::HfHubBrowserClient,
    transport::{PART_PROGRESS_META_SUFFIX, sleep_interruptible_ms},
    types::{
        CachedModelRecord, CachedModelsRegistry, DownloadControlFlags, FileStreamContext,
        HF_CACHED_MODELS_INDEX_FILE, HfRepoSpec, OPFS_PATH_SEPARATOR, OpfsPartProgressMeta,
    },
};
use crate::{
    download::{DownloadProgress, RollingSha256Verifier},
    error::{Result, WebError},
    manifest::VerifiedManifest,
    opfs_handle::{
        OpfsSyncHandle, list_opfs_files_with_prefix, query_opfs_file_size, remove_opfs_file,
        rename_opfs_file,
    },
    protocol::OpfsCachedModelEntry,
    storage::OpfsHandleMultiplexer,
    verified_dir::sanitize_directory_prefix,
};

const VERIFIER_SEED_CHUNK_BYTES: usize = 1024 * 1024;
const OPFS_NOT_FOUND_ERROR_MARKER: &str = "NotFoundError";

/// Returns `true` when two repository or model identifiers normalize to the same non-empty OPFS
/// directory prefix (case-insensitively, mapping `/` and `:` to `__`).
#[must_use]
pub(crate) fn repo_ids_match(lhs: &str, rhs: &str) -> bool {
    let lhs_prefix = sanitize_directory_prefix(lhs);
    let rhs_prefix = sanitize_directory_prefix(rhs);
    !lhs_prefix.is_empty() && lhs_prefix.eq_ignore_ascii_case(&rhs_prefix)
}

fn is_opfs_not_found_error(err: &WebError) -> bool {
    matches!(err, WebError::Opfs(msg) if msg.contains(OPFS_NOT_FOUND_ERROR_MARKER))
}

fn collect_target_prefixes(repo_id: &str, matched_keys: &[String]) -> Vec<String> {
    let mut prefixes = Vec::new();
    let primary_dir = sanitize_directory_prefix(repo_id);
    if !primary_dir.is_empty() {
        prefixes.push(format!("{primary_dir}{OPFS_PATH_SEPARATOR}"));
    }
    for matched_key in matched_keys {
        let matched_dir = sanitize_directory_prefix(matched_key);
        if !matched_dir.is_empty() {
            let candidate = format!("{matched_dir}{OPFS_PATH_SEPARATOR}");
            if !prefixes.contains(&candidate) {
                prefixes.push(candidate);
            }
        }
    }
    prefixes
}

fn collect_protected_sibling_prefixes<I, S>(
    target_prefixes: &[String],
    remaining_repo_ids: I,
) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let target_lowers: Vec<String> = target_prefixes
        .iter()
        .map(|prefix| prefix.to_ascii_lowercase())
        .collect();
    let mut protected = Vec::new();
    for other_repo in remaining_repo_ids {
        let other_dir = sanitize_directory_prefix(other_repo.as_ref());
        if other_dir.is_empty() {
            continue;
        }
        let other_prefix_lower = format!("{other_dir}{OPFS_PATH_SEPARATOR}").to_ascii_lowercase();
        let is_longer_subprefix = target_lowers.iter().any(|target_lower| {
            other_prefix_lower.len() > target_lower.len()
                && other_prefix_lower.starts_with(target_lower)
        });
        if is_longer_subprefix && !protected.contains(&other_prefix_lower) {
            protected.push(other_prefix_lower);
        }
    }
    protected
}

fn is_protected_by_other_prefixes(file_key: &str, protected_prefixes: &[String]) -> bool {
    if protected_prefixes.is_empty() {
        return false;
    }
    let lower_key = file_key.to_ascii_lowercase();
    protected_prefixes
        .iter()
        .any(|other_prefix| lower_key.starts_with(other_prefix))
}

fn is_part_file(file_key: &str) -> bool {
    std::path::Path::new(file_key)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
}

impl HfHubBrowserClient {
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn load_verified_manifest(
        &self,
        spec: &HfRepoSpec,
    ) -> Result<VerifiedManifest> {
        let mut combined = VerifiedManifest::new();
        let repo_prefix = format!("{}{OPFS_PATH_SEPARATOR}", spec.sanitized_opfs_dir());
        let registry = self.load_cached_models_registry().await?;
        let protected_other_prefixes = collect_protected_sibling_prefixes(
            std::slice::from_ref(&repo_prefix),
            registry
                .records
                .keys()
                .filter(|key| !repo_ids_match(key, &spec.repo_id)),
        );
        let keys = [
            VerifiedManifest::FILE_NAME.to_owned(),
            spec.opfs_verified_manifest_key(),
        ];

        for key in keys {
            if let Some(size) = query_opfs_file_size(&key).await?
                && size > 0
            {
                let buf = self
                    .opfs_multiplexer()
                    .read_all_bytes_ephemeral(&key)
                    .await?;
                let json_str = String::from_utf8_lossy(&buf);
                let parsed = match VerifiedManifest::from_json_str(&json_str) {
                    Ok(m) => m,
                    Err(err) => {
                        tracing::warn!(%err, key = %key, "Ignoring unreadable verified manifest");
                        continue;
                    }
                };
                for (path, record) in parsed.files {
                    if path.starts_with(&repo_prefix)
                        && !is_protected_by_other_prefixes(&path, &protected_other_prefixes)
                    {
                        combined.files.insert(path, record);
                    }
                }
            }
        }

        Ok(combined)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn save_verified_manifest(
        &self,
        spec: &HfRepoSpec,
        verified: &VerifiedManifest,
    ) -> Result<()> {
        let mux = self.opfs_multiplexer();
        let per_repo_bytes = verified.to_json_string()?.into_bytes();
        mux.write_all_bytes_ephemeral(&spec.opfs_verified_manifest_key(), &per_repo_bytes)
            .await?;

        let global_key = VerifiedManifest::FILE_NAME;
        let mut merged_global = if let Some(size) = query_opfs_file_size(global_key).await?
            && size > 0
        {
            let raw = mux.read_all_bytes_ephemeral(global_key).await?;
            let json_str = String::from_utf8_lossy(&raw);
            match VerifiedManifest::from_json_str(&json_str) {
                Ok(existing) => existing,
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "Global verified manifest unreadable during merge; recreating from current repo"
                    );
                    VerifiedManifest::new()
                }
            }
        } else {
            VerifiedManifest::new()
        };
        for (path, record) in &verified.files {
            merged_global.files.insert(path.clone(), record.clone());
        }
        let global_bytes = merged_global.to_json_string()?.into_bytes();
        mux.write_all_bytes_ephemeral(global_key, &global_bytes)
            .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn load_cached_models_registry(&self) -> Result<CachedModelsRegistry> {
        let Some(size) = query_opfs_file_size(HF_CACHED_MODELS_INDEX_FILE).await? else {
            return Ok(CachedModelsRegistry::default());
        };
        if size == 0 {
            return Ok(CachedModelsRegistry::default());
        }
        let buf = self
            .opfs_multiplexer()
            .read_all_bytes_ephemeral(HF_CACHED_MODELS_INDEX_FILE)
            .await?;
        let text = String::from_utf8_lossy(&buf);
        match serde_json::from_str::<CachedModelsRegistry>(&text) {
            Ok(reg) => Ok(reg),
            Err(err) => {
                tracing::warn!(%err, "Failed to parse cached models registry; resetting");
                Ok(CachedModelsRegistry::default())
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn save_cached_models_registry(
        &self,
        registry: &CachedModelsRegistry,
    ) -> Result<()> {
        let json_bytes = serde_json::to_vec(registry)
            .map_err(|err| WebError::Opfs(format!("Failed to serialize model registry: {err}")))?;
        self.opfs_multiplexer()
            .write_all_bytes_ephemeral(HF_CACHED_MODELS_INDEX_FILE, &json_bytes)
            .await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub(crate) async fn record_cached_model(
        &self,
        repo_id: &str,
        opfs_files: Vec<String>,
        total_bytes: u64,
    ) -> Result<()> {
        let mut registry = self.load_cached_models_registry().await?;
        registry
            .records
            .retain(|existing_key, _record| !repo_ids_match(existing_key, repo_id));
        registry.records.insert(
            repo_id.to_owned(),
            CachedModelRecord {
                repo_id: repo_id.to_owned(),
                opfs_files,
                total_bytes,
            },
        );
        self.save_cached_models_registry(&registry).await
    }

    /// List all verified `HuggingFace` model repositories cached in OPFS (`L66.5`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if reading the OPFS registry fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn list_cached_models(&self) -> Result<Vec<OpfsCachedModelEntry>> {
        let registry = self.load_cached_models_registry().await?;
        let mut entries = Vec::with_capacity(registry.records.len());
        for record in registry.records.values() {
            let mut verified_files = 0usize;
            let mut total_bytes = 0u64;
            for file_key in &record.opfs_files {
                if let Some(sz) = self.opfs_multiplexer().file_size_or_query(file_key).await?
                    && sz > 0
                {
                    verified_files = verified_files.saturating_add(1);
                    total_bytes = total_bytes.saturating_add(sz);
                }
            }
            if verified_files > 0 {
                entries.push(OpfsCachedModelEntry {
                    repo_id: record.repo_id.clone(),
                    total_bytes,
                    verified_files,
                });
            }
        }
        Ok(entries)
    }

    /// Delete a cached `HuggingFace` repository and all of its verified, unverified, `.part`,
    /// and `.part.meta` files from OPFS (`L66.5`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if removing or updating OPFS files fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn delete_cached_model(&self, repo_id: &str) -> Result<()> {
        self.cancel_download(repo_id);
        let mux = self.opfs_multiplexer();
        if let Err(err) = mux.close_model_files(repo_id) {
            tracing::debug!(repo = %repo_id, error = %err, "Failed closing model files before delete_cached_model");
        }
        let mut registry = self.load_cached_models_registry().await?;
        let matched_keys: Vec<String> = registry
            .records
            .keys()
            .filter(|key| repo_ids_match(key, repo_id))
            .cloned()
            .collect();
        for matched_key in &matched_keys {
            if matched_key != repo_id {
                self.cancel_download(matched_key);
                if let Err(err) = mux.close_model_files(matched_key) {
                    tracing::debug!(
                        repo = %matched_key,
                        error = %err,
                        "Failed closing matched registry model files before delete_cached_model"
                    );
                }
            }
        }

        let target_prefixes = collect_target_prefixes(repo_id, &matched_keys);
        let protected_other_prefixes = collect_protected_sibling_prefixes(
            &target_prefixes,
            registry
                .records
                .keys()
                .filter(|key| !repo_ids_match(key, repo_id)),
        );

        let mut manifest_files_to_remove = BTreeSet::new();
        for target_prefix in &target_prefixes {
            let manifest_key = format!("{target_prefix}{}", VerifiedManifest::FILE_NAME);
            if !is_protected_by_other_prefixes(&manifest_key, &protected_other_prefixes) {
                manifest_files_to_remove.insert(manifest_key);
            }
        }

        let mut data_files_to_remove = BTreeSet::new();
        for matched_key in &matched_keys {
            if let Some(record) = registry.records.get(matched_key) {
                for file_key in &record.opfs_files {
                    if !is_protected_by_other_prefixes(file_key, &protected_other_prefixes) {
                        data_files_to_remove.insert(file_key.clone());
                        let part_key = flm_get::part_file_path(file_key);
                        let meta_key = part_meta_opfs_key(&part_key);
                        data_files_to_remove.insert(part_key);
                        data_files_to_remove.insert(meta_key);
                    }
                }
            }
        }
        for target_prefix in &target_prefixes {
            let matching = list_opfs_files_with_prefix(target_prefix).await?;
            for (file_key, _size_bytes) in matching {
                if is_protected_by_other_prefixes(&file_key, &protected_other_prefixes)
                    || manifest_files_to_remove.contains(&file_key)
                {
                    continue;
                }
                data_files_to_remove.insert(file_key);
            }
        }

        for file_key in &data_files_to_remove {
            remove_or_truncate_opfs_file(mux, file_key).await?;
        }
        for manifest_key in &manifest_files_to_remove {
            remove_or_truncate_opfs_file(mux, manifest_key).await?;
        }

        prune_repo_from_global_verified_manifest(mux, &target_prefixes, &protected_other_prefixes)
            .await;

        if let Some(crumb) = crate::memory_budget::read_opfs_load_death_breadcrumb(mux).await
            && repo_ids_match(&crumb.model_id, repo_id)
        {
            tracing::info!(
                breadcrumb_model = %crumb.model_id,
                deleted_repo = %repo_id,
                consecutive_deaths = crumb.consecutive_deaths,
                "Disarming stale OPFS load-death breadcrumb for deleted model"
            );
            crate::memory_budget::disarm_opfs_load_death_breadcrumb(mux).await;
        }

        registry
            .records
            .retain(|key, _record| !repo_ids_match(key, repo_id));
        self.save_cached_models_registry(&registry).await
    }

    /// Cancel an active or paused download for `repo_id` and remove all `.part` and `.part.meta`
    /// files belonging to `repo_id` from OPFS, returning the number of `.part` bytes reclaimed.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if enumerating or deleting OPFS files fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn cancel_and_remove_part_files(&self, repo_id: &str) -> Result<u64> {
        self.cancel_download(repo_id);
        let mux = self.opfs_multiplexer();
        let registry = self.load_cached_models_registry().await?;
        let spec = HfRepoSpec::new(repo_id);
        let sanitized_dir = spec.sanitized_opfs_dir();
        if sanitized_dir.is_empty() {
            return Ok(0);
        }
        let repo_prefix = format!("{sanitized_dir}{OPFS_PATH_SEPARATOR}");
        let target_prefixes = std::slice::from_ref(&repo_prefix);
        let protected_other_prefixes = collect_protected_sibling_prefixes(
            target_prefixes,
            registry
                .records
                .keys()
                .filter(|key| !repo_ids_match(key, repo_id)),
        );
        let matching = list_opfs_files_with_prefix(&repo_prefix).await?;
        let mut reclaimed_bytes = 0u64;
        for (file_key, size_bytes) in matching {
            if is_protected_by_other_prefixes(&file_key, &protected_other_prefixes) {
                continue;
            }
            if is_part_file(&file_key) || file_key.ends_with(PART_PROGRESS_META_SUFFIX) {
                remove_or_truncate_opfs_file(mux, &file_key).await?;
                if is_part_file(&file_key) {
                    reclaimed_bytes = reclaimed_bytes.saturating_add(size_bytes);
                }
            }
        }
        Ok(reclaimed_bytes)
    }

    /// Enumerate all partial (`.part`) downloads currently stored in OPFS across all repositories.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if enumerating or reading OPFS metadata fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn list_partial_downloads(&self) -> Result<Vec<OpfsPartProgressMeta>> {
        let all_files = list_opfs_files_with_prefix("").await?;
        let mux = self.opfs_multiplexer();
        let mut partials = Vec::new();
        for (file_key, size_bytes) in all_files {
            if !is_part_file(&file_key) || size_bytes == 0 {
                continue;
            }
            if let Some(mut meta) = read_part_progress_meta_from_opfs(mux, &file_key).await? {
                meta.persisted_bytes = size_bytes;
                partials.push(meta);
                continue;
            }
            let opfs_key = file_key.strip_suffix(".part").unwrap_or(&file_key);
            let (repo_id, rfilename) = split_opfs_key_repo_and_filename(opfs_key);
            partials.push(OpfsPartProgressMeta {
                repo_id,
                rfilename,
                opfs_key: opfs_key.to_owned(),
                persisted_bytes: size_bytes,
                expected_total_bytes: size_bytes,
                expected_digest: None,
                etag: None,
            });
        }
        Ok(partials)
    }

    /// Query the persisted byte length of an in-flight `.part` file in OPFS (`L66.2`).
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if querying OPFS metadata fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn query_partial_download_bytes(
        &self,
        spec: &HfRepoSpec,
        rfilename: &str,
    ) -> Result<u64> {
        let opfs_key = spec.opfs_file_key(rfilename);
        let part_key = flm_get::part_file_path(&opfs_key);
        if let Some(sz) = query_opfs_file_size(&part_key).await?
            && sz > 0
        {
            return Ok(sz);
        }
        if let Some(sz) = query_opfs_file_size(&opfs_key).await? {
            return Ok(sz);
        }
        Ok(0)
    }

    /// Read the persisted [`OpfsPartProgressMeta`] sidecar for `<opfs_key>.part.meta`, if present.
    ///
    /// # Errors
    /// Returns [`WebError`] if reading OPFS fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is !Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn load_part_progress_meta(
        &self,
        spec: &HfRepoSpec,
        rfilename: &str,
    ) -> Result<Option<OpfsPartProgressMeta>> {
        let opfs_key = spec.opfs_file_key(rfilename);
        let part_key = flm_get::part_file_path(&opfs_key);
        read_part_progress_meta_from_opfs(self.opfs_multiplexer(), &part_key).await
    }
}

/// Return the OPFS sidecar filename `<part_opfs_key>.meta`.
#[must_use]
pub fn part_meta_opfs_key(part_opfs_key: &str) -> String {
    format!("{part_opfs_key}{PART_PROGRESS_META_SUFFIX}")
}

pub(crate) fn split_opfs_key_repo_and_filename(opfs_key: &str) -> (String, String) {
    match opfs_key.split_once("__") {
        Some((org, after_org)) => match after_org.split_once("__") {
            Some((repo, rest)) => (format!("{org}/{repo}"), rest.replace("__", "/")),
            None => (org.to_owned(), after_org.replace("__", "/")),
        },
        None => (opfs_key.to_owned(), opfs_key.to_owned()),
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
async fn remove_or_truncate_opfs_file(
    multiplexer: &OpfsHandleMultiplexer,
    file_key: &str,
) -> Result<()> {
    multiplexer.close_file(file_key)?;
    let Some(_existing_size) = query_opfs_file_size(file_key).await? else {
        return Ok(());
    };
    if let Err(remove_err) = remove_opfs_file(file_key).await {
        if is_opfs_not_found_error(&remove_err) {
            tracing::debug!(%remove_err, key = %file_key, "OPFS file already absent during removal");
            return Ok(());
        }
        tracing::warn!(%remove_err, key = %file_key, "remove_opfs_file failed; attempting 0-byte truncate fallback");
        if let Err(trunc_err) = multiplexer.write_all_bytes_ephemeral(file_key, &[]).await {
            return Err(WebError::Opfs(format!(
                "Failed to remove or truncate OPFS file '{file_key}': remove error ({remove_err}); truncate error ({trunc_err})"
            )));
        }
    }
    Ok(())
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
async fn prune_repo_from_global_verified_manifest(
    multiplexer: &OpfsHandleMultiplexer,
    target_prefixes: &[String],
    protected_other_prefixes: &[String],
) {
    if target_prefixes.is_empty() {
        return;
    }
    let key = VerifiedManifest::FILE_NAME;
    match query_opfs_file_size(key).await {
        Ok(Some(sz)) if sz > 0 => {}
        Ok(_absent_or_empty) => return,
        Err(err) => {
            tracing::trace!(%err, "Failed querying global verified manifest size");
            return;
        }
    }
    let buf = match multiplexer.read_all_bytes_ephemeral(key).await {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!(%err, "Failed reading global verified manifest for prune");
            return;
        }
    };
    let json_str = String::from_utf8_lossy(&buf);
    let mut parsed = match VerifiedManifest::from_json_str(&json_str) {
        Ok(p) => p,
        Err(err) => {
            tracing::debug!(%err, "Failed parsing global verified manifest");
            return;
        }
    };
    let target_lowers: Vec<String> = target_prefixes
        .iter()
        .map(|prefix| prefix.to_ascii_lowercase())
        .collect();
    let before_len = parsed.files.len();
    parsed.files.retain(|path, _record| {
        let lower = path.to_ascii_lowercase();
        let matches_target = target_lowers.iter().any(|prefix| lower.starts_with(prefix));
        !matches_target || is_protected_by_other_prefixes(path, protected_other_prefixes)
    });
    if parsed.files.len() == before_len {
        return;
    }
    let json_bytes = match parsed.to_json_string() {
        Ok(s) => s.into_bytes(),
        Err(err) => {
            tracing::debug!(%err, "Failed serializing global verified manifest");
            return;
        }
    };
    if let Err(err) = multiplexer
        .write_all_bytes_ephemeral(key, &json_bytes)
        .await
    {
        tracing::debug!(%err, "Failed writing global verified manifest");
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn write_part_progress_meta_to_opfs(
    multiplexer: &OpfsHandleMultiplexer,
    part_opfs_key: &str,
    meta: &OpfsPartProgressMeta,
) -> Result<()> {
    let meta_key = part_meta_opfs_key(part_opfs_key);
    let json_bytes = serde_json::to_vec(meta).map_err(|err| {
        WebError::Opfs(format!("Failed to serialize OpfsPartProgressMeta: {err}"))
    })?;
    let _part_pin = multiplexer
        .has_cached_handle(part_opfs_key)
        .then(|| multiplexer.pin_file_scoped(part_opfs_key));
    multiplexer
        .write_all_bytes_ephemeral(&meta_key, &json_bytes)
        .await
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn read_part_progress_meta_from_opfs(
    multiplexer: &OpfsHandleMultiplexer,
    part_opfs_key: &str,
) -> Result<Option<OpfsPartProgressMeta>> {
    let meta_key = part_meta_opfs_key(part_opfs_key);
    let Some(size) = query_opfs_file_size(&meta_key).await? else {
        return Ok(None);
    };
    if size == 0 {
        return Ok(None);
    }
    let _part_pin = multiplexer
        .has_cached_handle(part_opfs_key)
        .then(|| multiplexer.pin_file_scoped(part_opfs_key));
    let buf = multiplexer.read_all_bytes_ephemeral(&meta_key).await?;
    match serde_json::from_slice::<OpfsPartProgressMeta>(&buf) {
        Ok(meta) => Ok(Some(meta)),
        Err(err) => {
            tracing::debug!(%err, key = %meta_key, "Ignoring unreadable OpfsPartProgressMeta sidecar");
            Ok(None)
        }
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn cleanup_part_progress_meta_in_opfs(
    multiplexer: &OpfsHandleMultiplexer,
    part_opfs_key: &str,
) {
    let meta_key = part_meta_opfs_key(part_opfs_key);
    if let Err(err) = multiplexer.close_file(&meta_key) {
        tracing::debug!(%err, key = %meta_key, "Failed releasing OpfsPartProgressMeta handle");
    }
    match query_opfs_file_size(&meta_key).await {
        Ok(Some(_)) => {
            if let Err(err) = remove_opfs_file(&meta_key).await {
                tracing::debug!(%err, key = %meta_key, "Failed removing OpfsPartProgressMeta sidecar");
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::trace!(%err, key = %meta_key, "Failed querying OpfsPartProgressMeta sidecar size");
        }
    }
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn migrate_unverified_opfs_file_to_part(
    opfs_key: &str,
    part_opfs_key: &str,
    expected_total: Option<u64>,
) -> Result<()> {
    let part_size = if let Some(sz) = query_opfs_file_size(part_opfs_key).await? {
        sz
    } else {
        tracing::trace!(part_opfs_key, "no existing part file");
        0
    };
    if part_size > 0 {
        return Ok(());
    }
    let Some(existing_dest_size) = query_opfs_file_size(opfs_key).await? else {
        return Ok(());
    };
    if existing_dest_size == 0 {
        return Ok(());
    }
    if expected_total.is_none_or(|total| existing_dest_size <= total) {
        rename_opfs_file(opfs_key, part_opfs_key).await?;
    }
    Ok(())
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn check_or_wait_download_controls(
    controls: &DownloadControlFlags,
    repo_id: &str,
    persisted_bytes: u64,
) -> Result<()> {
    use std::sync::atomic::Ordering;

    if controls.abort_flag.load(Ordering::Acquire) {
        return Err(WebError::DownloadCancelled {
            repo_id: repo_id.to_owned(),
            persisted_bytes,
        });
    }
    while controls.pause_flag.load(Ordering::Acquire) {
        if controls.abort_flag.load(Ordering::Acquire) {
            return Err(WebError::DownloadCancelled {
                repo_id: repo_id.to_owned(),
                persisted_bytes,
            });
        }
        if controls.return_on_pause.load(Ordering::Acquire) {
            return Err(WebError::DownloadPaused {
                repo_id: repo_id.to_owned(),
                persisted_bytes,
            });
        }
        sleep_interruptible_ms(
            super::transport::CONTROL_POLL_SLICE_MS,
            repo_id,
            persisted_bytes,
            Some(&controls.abort_flag),
            Some(&controls.pause_flag),
            controls.return_on_pause.load(Ordering::Acquire),
        )
        .await?;
    }
    Ok(())
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn resolve_initial_part_offset(
    ctx: &FileStreamContext<'_>,
    on_progress: &mut impl FnMut(DownloadProgress),
) -> Result<Option<(u64, String)>> {
    let existing_len = ctx.handle.get_size()?;
    if existing_len == 0 {
        return Ok(None);
    }
    if let Some((expected_total, ref expected_sha)) = ctx.known_lfs {
        if existing_len > expected_total {
            ctx.handle.truncate(0)?;
            return Ok(None);
        }
        if existing_len == expected_total {
            match ctx.download_manager.verify_handle_integrity(
                ctx.handle,
                expected_sha,
                expected_total,
                &mut *on_progress,
            ) {
                Ok(()) => return Ok(Some((expected_total, expected_sha.clone()))),
                Err(err) => {
                    tracing::warn!(%err, file = %ctx.opfs_key, "Existing OPFS .part file failed SHA-256 verification; truncating to 0");
                    ctx.handle.truncate(0)?;
                    return Ok(None);
                }
            }
        }
        return Ok(None);
    }
    if let Some(expected_total) = ctx.expected_size
        && existing_len < expected_total
    {
        return Ok(None);
    }
    if let Some(meta) =
        read_part_progress_meta_from_opfs(ctx.ingestor.multiplexer(), ctx.part_opfs_key).await?
        && meta.persisted_bytes == existing_len
        && (meta.expected_total_bytes == 0 || existing_len < meta.expected_total_bytes)
    {
        return Ok(None);
    }
    ctx.handle.truncate(0)?;
    Ok(None)
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is !Send on wasm32 single-threaded runtime"
    )
)]
pub(crate) async fn persist_part_meta_checkpoint_with_etag(
    ctx: &FileStreamContext<'_>,
    persisted_bytes: u64,
    etag: Option<&str>,
) {
    let meta = OpfsPartProgressMeta {
        repo_id: ctx.spec.repo_id.clone(),
        rfilename: ctx.rfilename.to_owned(),
        opfs_key: ctx.opfs_key.to_owned(),
        persisted_bytes,
        expected_total_bytes: if let Some(sz) = ctx.expected_size {
            sz
        } else {
            tracing::trace!("expected_size not set for part meta");
            0
        },
        expected_digest: ctx.known_lfs.as_ref().map(|(_, sha)| sha.clone()),
        etag: etag.map(ToOwned::to_owned),
    };
    if let Err(err) =
        write_part_progress_meta_to_opfs(ctx.ingestor.multiplexer(), ctx.part_opfs_key, &meta).await
    {
        tracing::debug!(%err, file = %ctx.part_opfs_key, "Failed writing .part.meta sidecar");
    }
}

pub(crate) fn seed_verifier_from_handle(
    handle: &OpfsSyncHandle,
    existing_len: u64,
    verifier: &mut RollingSha256Verifier,
) -> Result<()> {
    let mut buf = vec![0u8; VERIFIER_SEED_CHUNK_BYTES];
    let mut offset = 0u64;
    while offset < existing_len {
        let rem = existing_len.saturating_sub(offset);
        let buf_cap = u64::try_from(buf.len())
            .map_err(|err| WebError::Download(format!("Buffer cap conversion error: {err}")))?;
        let to_read = usize::try_from(rem.min(buf_cap))
            .map_err(|err| WebError::Download(format!("Read length conversion error: {err}")))?;
        let slice = buf
            .get_mut(..to_read)
            .ok_or_else(|| WebError::Download("Buffer slice error".to_owned()))?;
        let read_bytes = handle.read_at(offset, slice)?;
        if read_bytes == 0 {
            return Err(WebError::Download(format!(
                "Unexpected EOF seeding rolling SHA-256 verifier at offset {offset}"
            )));
        }
        let valid = slice
            .get(..read_bytes)
            .ok_or_else(|| WebError::Download("Valid slice error".to_owned()))?;
        verifier.update(valid);
        let read_u64 = u64::try_from(read_bytes)
            .map_err(|err| WebError::Download(format!("Read u64 overflow: {err}")))?;
        offset = offset
            .checked_add(read_u64)
            .ok_or_else(|| WebError::Download("Seed offset overflow".to_owned()))?;
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn fetch_with_request(request: &web_sys::Request) -> Result<js_sys::Promise> {
    use wasm_bindgen::JsCast;

    if let Some(window) = web_sys::window() {
        return Ok(window.fetch_with_request(request));
    }
    let global = js_sys::global();
    match global.dyn_into::<web_sys::WorkerGlobalScope>() {
        Ok(worker) => Ok(worker.fetch_with_request(request)),
        Err(err) => Err(WebError::Capability(format!(
            "Neither Window nor WorkerGlobalScope available for Request fetch: {err:?}"
        ))),
    }
}

/// Helper to compute lowercase hex SHA-256 of a byte slice.
#[must_use]
pub fn compute_sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_opfs_key_repo_and_filename_splits_org_repo_and_nested_path() {
        let (repo, file) =
            split_opfs_key_repo_and_filename("Qwen__Qwen3-0.6B-4bit__model.safetensors");
        assert_eq!(repo, "Qwen/Qwen3-0.6B-4bit");
        assert_eq!(file, "model.safetensors");

        let (repo_nested, file_nested) =
            split_opfs_key_repo_and_filename("mlx-community__Qwen3-4B__weights__shard-001.bin");
        assert_eq!(repo_nested, "mlx-community/Qwen3-4B");
        assert_eq!(file_nested, "weights/shard-001.bin");
    }

    #[test]
    fn test_repo_ids_match_normalizes_separators_and_case() {
        assert!(repo_ids_match("Org/Repo", "org/repo"));
        assert!(repo_ids_match("Org/Repo", "org__repo"));
        assert!(repo_ids_match("Org/Repo:Q4_K_M", "org/repo:q4_k_m"));
        assert!(repo_ids_match("Org/Repo:Q4_K_M", "org__repo__q4_k_m"));
        assert!(!repo_ids_match("Org/Repo", "Org/Repo:Q4_K_M"));
        assert!(!repo_ids_match("", ""));
        assert!(!repo_ids_match(" / ", " / "));
    }

    #[test]
    fn test_collect_protected_sibling_prefixes_protects_only_longer_children() {
        let base_targets = vec!["org__repo__".to_owned()];
        let remaining = ["org/repo:Q4_K_M", "org/repo:Q8_0", "other/model"];
        let protected = collect_protected_sibling_prefixes(&base_targets, remaining);
        assert_eq!(
            protected,
            vec![
                "org__repo__q4_k_m__".to_owned(),
                "org__repo__q8_0__".to_owned()
            ]
        );
        assert!(is_protected_by_other_prefixes(
            "org__repo__Q4_K_M__model.gguf",
            &protected
        ));
        assert!(!is_protected_by_other_prefixes(
            "org__repo__config.json",
            &protected
        ));

        // Deleting the :QUANT variant must NOT treat the shorter base prefix as a protected child.
        let quant_targets = vec!["org__repo__Q4_K_M__".to_owned()];
        let quant_protected = collect_protected_sibling_prefixes(&quant_targets, ["org/repo"]);
        assert_eq!(quant_protected.len(), 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod native_tests {
        use std::sync::Arc;

        use super::*;
        use crate::{
            manifest::{ModelArtefact, VerifiedManifestExt},
            memory_budget::{begin_opfs_load_death_breadcrumb, read_opfs_load_death_breadcrumb},
            opfs_handle::{clear_mock_files, lock_mock_test, register_mock_file},
            storage::OpfsIoPriority,
        };

        #[tokio::test]
        async fn test_save_verified_manifest_preserves_other_models_in_global_manifest()
        -> Result<()> {
            let _lock = lock_mock_test();
            clear_mock_files();

            let mux = Arc::new(OpfsHandleMultiplexer::new());
            let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));
            let spec_a = HfRepoSpec::new("org/model-a");
            let spec_b = HfRepoSpec::new("org/model-b");
            let sha = "a".repeat(64);

            let key_a = spec_a.opfs_file_key("model.safetensors");
            let key_b = spec_b.opfs_file_key("model.safetensors");
            let mut manifest_a = VerifiedManifest::new();
            manifest_a.add_verified(ModelArtefact::new(key_a.clone(), 128, sha.clone()));
            client.save_verified_manifest(&spec_a, &manifest_a).await?;

            let mut manifest_b = VerifiedManifest::new();
            manifest_b.add_verified(ModelArtefact::new(key_b.clone(), 256, sha));
            client.save_verified_manifest(&spec_b, &manifest_b).await?;

            let global_raw = mux
                .read_all_bytes_ephemeral(VerifiedManifest::FILE_NAME)
                .await?;
            let global = VerifiedManifest::from_json_str(&String::from_utf8_lossy(&global_raw))?;
            assert!(global.files.contains_key(&key_a));
            assert!(global.files.contains_key(&key_b));

            let repo_b_raw = mux
                .read_all_bytes_ephemeral(&spec_b.opfs_verified_manifest_key())
                .await?;
            let repo_b = VerifiedManifest::from_json_str(&String::from_utf8_lossy(&repo_b_raw))?;
            assert!(!repo_b.files.contains_key(&key_a));
            assert!(repo_b.files.contains_key(&key_b));
            Ok(())
        }

        #[tokio::test]
        async fn test_delete_cached_model_preserves_quant_sibling_and_disarms_breadcrumb()
        -> Result<()> {
            let _lock = lock_mock_test();
            clear_mock_files();

            let mux = Arc::new(OpfsHandleMultiplexer::new());
            let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));
            let base_spec = HfRepoSpec::new("Org/Repo");
            let quant_spec = HfRepoSpec::new("Org/Repo:Q4_K_M");
            let sha = "b".repeat(64);

            let base_file = base_spec.opfs_file_key("model.safetensors");
            let quant_file = quant_spec.opfs_file_key("model-Q4_K_M.gguf");
            register_mock_file(&base_file, vec![0x11u8; 64]);
            register_mock_file(&quant_file, vec![0x22u8; 96]);

            let mut base_manifest = VerifiedManifest::new();
            base_manifest.add_verified(ModelArtefact::new(base_file.clone(), 64, sha.clone()));
            client
                .save_verified_manifest(&base_spec, &base_manifest)
                .await?;
            client
                .record_cached_model("Org/Repo", vec![base_file.clone()], 64)
                .await?;

            let mut quant_manifest = VerifiedManifest::new();
            quant_manifest.add_verified(ModelArtefact::new(quant_file.clone(), 96, sha));
            client
                .save_verified_manifest(&quant_spec, &quant_manifest)
                .await?;
            client
                .record_cached_model("Org/Repo:Q4_K_M", vec![quant_file.clone()], 96)
                .await?;

            let prior = begin_opfs_load_death_breadcrumb(&mux, "Org/Repo", 0, 2, 1_000).await;
            assert!(prior.is_none());
            assert!(read_opfs_load_death_breadcrumb(&mux).await.is_some());

            // Delete base model using lowercase sanitized key -> must remove Org/Repo and disarm its
            // breadcrumb while keeping Org/Repo:Q4_K_M intact in OPFS, registry, and global manifest.
            client.delete_cached_model("org__repo").await?;
            assert_eq!(query_opfs_file_size(&base_file).await?, None);
            assert_eq!(
                query_opfs_file_size(&base_spec.opfs_verified_manifest_key()).await?,
                None
            );
            assert_eq!(query_opfs_file_size(&quant_file).await?, Some(96));
            assert!(
                query_opfs_file_size(&quant_spec.opfs_verified_manifest_key())
                    .await?
                    .is_some()
            );
            assert!(read_opfs_load_death_breadcrumb(&mux).await.is_none());

            let remaining = client.list_cached_models().await?;
            assert_eq!(remaining.len(), 1);
            assert_eq!(remaining[0].repo_id, "Org/Repo:Q4_K_M");

            let global_raw = mux
                .read_all_bytes_ephemeral(VerifiedManifest::FILE_NAME)
                .await?;
            let global = VerifiedManifest::from_json_str(&String::from_utf8_lossy(&global_raw))?;
            assert!(!global.files.contains_key(&base_file));
            assert!(global.files.contains_key(&quant_file));

            // Deleting Org/Repo:Q4_K_M (case-insensitively) must preserve another model's breadcrumb.
            let prior_other =
                begin_opfs_load_death_breadcrumb(&mux, "Org/Unrelated", 0, 2, 2_000).await;
            assert!(prior_other.is_none());
            client.delete_cached_model("org/repo:q4_k_m").await?;
            assert_eq!(query_opfs_file_size(&quant_file).await?, None);
            assert_eq!(client.list_cached_models().await?.len(), 0);
            let kept = read_opfs_load_death_breadcrumb(&mux)
                .await
                .expect("unrelated model breadcrumb must remain");
            assert_eq!(kept.model_id, "Org/Unrelated");
            Ok(())
        }

        #[tokio::test]
        async fn test_delete_cached_model_errors_and_retains_registry_when_shard_locked()
        -> Result<()> {
            let _lock = lock_mock_test();
            clear_mock_files();

            let mux = Arc::new(OpfsHandleMultiplexer::new());
            let client = HfHubBrowserClient::with_multiplexer(Arc::clone(&mux));
            let spec = HfRepoSpec::new("Org/Locked");
            let shard = spec.opfs_file_key("model.safetensors");
            register_mock_file(&shard, vec![0x5Au8; 128]);
            client
                .record_cached_model("Org/Locked", vec![shard.clone()], 128)
                .await?;

            let guard = mux.acquire_handle(&shard, OpfsIoPriority::CriticalRepair)?;
            let err = client
                .delete_cached_model("Org/Locked")
                .await
                .expect_err("locked OPFS shard must surface delete error loudly");
            assert!(matches!(err, WebError::Opfs(_msg)));
            assert_eq!(client.list_cached_models().await?.len(), 1);

            drop(guard);
            client.delete_cached_model("Org/Locked").await?;
            assert_eq!(client.list_cached_models().await?.len(), 0);
            assert_eq!(query_opfs_file_size(&shard).await?, None);
            Ok(())
        }
    }
}
