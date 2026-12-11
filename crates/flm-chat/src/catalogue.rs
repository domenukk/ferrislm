//! Model catalogue, directory scanning, metadata parsing, and lifecycle status validation.

use std::{
    collections::HashMap,
    fmt,
    path::{Path, PathBuf},
};

use flm_common::ModelSpec;
pub use flm_common::model_card::ModelResidency;

use crate::error::ChatError;

/// Subdirectory name for installed models.
pub const DIR_MODELS: &str = "models";

/// Environment variable overriding or adding a local models search root.
pub const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";

const ENV_HOME: &str = "HOME";
const ENV_USERPROFILE: &str = "USERPROFILE";
const CACHE_SUBDIR_DOT_CACHE: &str = ".cache";
const CACHE_SUBDIR_FLM: &str = "flm";
const MAX_EXE_ANCESTOR_INDEX: usize = 3;

fn push_unique_model_root(
    roots: &mut Vec<PathBuf>,
    seen: &mut std::collections::HashSet<PathBuf>,
    dir: PathBuf,
) {
    if !dir.as_os_str().is_empty() && dir.is_dir() && seen.insert(dir.clone()) {
        roots.push(dir);
    }
}

fn is_safe_relative_subpath(raw: &str) -> bool {
    !raw.is_empty()
        && !Path::new(raw).components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
}

/// Returns `true` when `dir` is a directory containing a readable `config.json` or `model_spec.json`.
#[must_use]
pub fn has_valid_model_config(dir: &Path) -> bool {
    dir.is_dir() && (dir.join(FILE_CONFIG_JSON).is_file() || dir.join(FILE_MODEL_SPEC).is_file())
}

fn is_resolvable_local_model_dir(dir: &Path) -> bool {
    has_valid_model_config(dir) || flm_get::CheckpointPackKind::from_local_path(dir).is_some()
}

/// Discovers deduplicated local model root directories starting from `start`.
///
/// Checks `FLM_MODELS_DIR`, `<shared_store_dir>/models`, `start.ancestors()` `<ancestor>/models`,
/// executable ancestors (`current_exe()` up to `.nth(3)`) `<exe_root>/models`,
/// `~/.cache/flm/models`, and `~/models` (`HOME` or `USERPROFILE`).
#[must_use]
pub fn candidate_model_roots(start: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen = std::collections::HashSet::new();

    if let Some(env_dir) = std::env::var_os(ENV_FLM_MODELS_DIR).filter(|v| !v.is_empty()) {
        push_unique_model_root(&mut roots, &mut seen, PathBuf::from(env_dir));
        return roots;
    }

    push_unique_model_root(
        &mut roots,
        &mut seen,
        flm_config::resolve_shared_store_dir(None).join(DIR_MODELS),
    );

    for ancestor in start.ancestors() {
        if !ancestor.as_os_str().is_empty() {
            push_unique_model_root(&mut roots, &mut seen, ancestor.join(DIR_MODELS));
        }
    }
    if start.is_relative() {
        match std::env::current_dir() {
            Ok(cwd) => {
                let joined = if start.as_os_str().is_empty() || start == Path::new(".") {
                    cwd
                } else {
                    cwd.join(start)
                };
                for ancestor in joined.ancestors() {
                    push_unique_model_root(&mut roots, &mut seen, ancestor.join(DIR_MODELS));
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "Failed reading current_dir in candidate_model_roots");
            }
        }
    }

    match std::env::current_exe() {
        Ok(exe) => {
            for exe_root in exe.ancestors().take(MAX_EXE_ANCESTOR_INDEX + 1) {
                push_unique_model_root(&mut roots, &mut seen, exe_root.join(DIR_MODELS));
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "Failed reading current_exe in candidate_model_roots");
        }
    }

    if let Some(home) = std::env::var_os(ENV_HOME)
        .or_else(|| std::env::var_os(ENV_USERPROFILE))
        .filter(|v| !v.is_empty())
    {
        let home_path = PathBuf::from(home);
        push_unique_model_root(
            &mut roots,
            &mut seen,
            home_path
                .join(CACHE_SUBDIR_DOT_CACHE)
                .join(CACHE_SUBDIR_FLM)
                .join(DIR_MODELS),
        );
        push_unique_model_root(&mut roots, &mut seen, home_path.join(DIR_MODELS));
    }

    roots
}

/// Resolves a model identifier, alias, or repository slug (`model_dir`) across `roots`
/// using [`flm_get::candidate_folder_names`] and case-insensitive directory matching.
#[must_use]
pub fn resolve_named_model_in_roots(model_dir: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let raw_cow = model_dir.to_string_lossy();
    let raw = raw_cow.trim();
    if raw.is_empty() {
        return None;
    }
    let stripped_rev = raw.split_once('@').map_or(raw, |(base, _)| base);

    #[cfg(not(target_arch = "wasm32"))]
    let candidates = {
        let mut list = flm_get::candidate_folder_names(raw);
        if let Some(fname) = Path::new(stripped_rev).file_name().and_then(|s| s.to_str())
            && fname != raw
        {
            for extra in flm_get::candidate_folder_names(fname) {
                if !list.contains(&extra) {
                    list.push(extra);
                }
            }
        }
        list
    };
    #[cfg(target_arch = "wasm32")]
    let candidates = vec![stripped_rev.replace('/', "--")];

    for root in roots {
        if stripped_rev.contains('/') && is_safe_relative_subpath(stripped_rev) {
            let nested = root.join(stripped_rev);
            if is_resolvable_local_model_dir(&nested) {
                return Some(nested);
            }
        }
        for cand in &candidates {
            if !is_safe_relative_subpath(cand) {
                continue;
            }
            let direct = root.join(cand);
            if is_resolvable_local_model_dir(&direct) {
                return Some(direct);
            }
        }
        let entries = match std::fs::read_dir(root) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable model root");
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable model root entry");
                    continue;
                }
            };
            let path = entry.path();
            let Some(dir_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if candidates.iter().any(|c| dir_name.eq_ignore_ascii_case(c))
                && is_resolvable_local_model_dir(&path)
            {
                return Some(path);
            }
        }
    }
    None
}

/// Default model name identifier.
pub const DEFAULT_MODEL_NAME: &str = "edge0-8b";

/// Marker filename indicating a model download is in progress.
pub const FILE_DOWNLOADING_MARKER: &str = ".downloading";

/// Marker filename indicating model repacking is in progress.
pub const FILE_REPACKING_MARKER: &str = ".repacking";

/// Marker filename indicating a model download or repacking failure.
pub const FILE_FAILED_MARKER: &str = ".failed";

/// Canonical JSON filename containing `ModelSpec` definition.
pub const FILE_MODEL_SPEC: &str = "model_spec.json";

/// Standard `HuggingFace` `config.json` filename.
pub const FILE_CONFIG_JSON: &str = "config.json";

/// String discriminator for ready model status.
pub const MODEL_STATUS_READY: &str = "ready";

/// String discriminator for downloading model status.
pub const MODEL_STATUS_DOWNLOADING: &str = "downloading";

/// String discriminator for repacking model status.
pub const MODEL_STATUS_REPACKING: &str = "repacking";

/// String discriminator for failed model status.
pub const MODEL_STATUS_FAILED: &str = "failed";

/// Model lifecycle and readiness status.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ModelStatus {
    /// Model is fully downloaded, repacked, and ready for inference.
    Ready,
    /// Model weights or assets are currently being downloaded.
    Downloading,
    /// Model checkpoint is undergoing offline format repacking.
    Repacking,
    /// Model installation, download, or verification failed.
    Failed,
}

impl ModelStatus {
    /// Returns the static string representation of the model status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => MODEL_STATUS_READY,
            Self::Downloading => MODEL_STATUS_DOWNLOADING,
            Self::Repacking => MODEL_STATUS_REPACKING,
            Self::Failed => MODEL_STATUS_FAILED,
        }
    }

    /// Returns `true` if the model is ready to serve inference.
    #[must_use]
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }
}

impl fmt::Display for ModelStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Catalogued model entry containing on-disk location, readiness status, disk usage, and optional specification.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelEntry {
    /// Unique model identifier (typically directory name or model tag).
    pub id: String,
    /// Path to model directory on disk.
    pub path: PathBuf,
    /// Current readiness lifecycle status.
    pub status: ModelStatus,
    /// Total disk consumption in bytes.
    pub disk_usage_bytes: u64,
    /// Parsed model architecture specification, if valid and available.
    pub spec: Option<ModelSpec>,
    /// Optional status diagnostic or error description.
    pub status_message: Option<String>,
}

impl ModelEntry {
    /// Creates a new `ModelEntry`.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        path: PathBuf,
        status: ModelStatus,
        disk_usage_bytes: u64,
        spec: Option<ModelSpec>,
    ) -> Self {
        Self {
            id: id.into(),
            path,
            status,
            disk_usage_bytes,
            spec,
            status_message: None,
        }
    }

    /// Converts this entry into a [`ModelCard`] with [`ModelResidency::Unloaded`] (`L100.B.1`).
    #[must_use]
    pub fn to_model_card(&self) -> ModelCard {
        self.to_model_card_with_residency(ModelResidency::Unloaded)
    }

    /// Converts this entry into a [`ModelCard`] with explicit [`ModelResidency`] (`L100.B.1`, `L191.A`).
    #[must_use]
    pub fn to_model_card_with_residency(&self, residency: ModelResidency) -> ModelCard {
        if self.spec.is_none() && self.path.exists() {
            return ModelCard::from_entry(
                self,
                residency,
                ModelMeasurements::Unmeasured,
                flm_agent::capabilities::ModelCapabilities::local_default(flm_agent::TokenCount(0)),
            );
        }
        let (layers, max_context, is_moe, quantisation) = match &self.spec {
            Some(spec) => {
                let layers = spec.layers.len();
                let max_ctx = spec.max_position_embeddings();
                let moe = spec
                    .mlp_cfgs
                    .iter()
                    .any(|m| matches!(m, flm_common::spec::MlpSpec::Moe(_)));
                (layers, max_ctx, moe, format_quant_scheme_code(&spec.quant))
            }
            None => (32, 32_768, false, DEFAULT_QUANT_CODE.to_owned()),
        };
        let params_total = self.disk_usage_bytes.saturating_mul(2);
        let (params_active, residency_class) = if is_moe {
            (params_total.div_euclid(3), ResidencyClass::Streaming)
        } else {
            (params_total, ResidencyClass::Resident)
        };
        let max_ctx_u32 = match u32::try_from(max_context) {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!("context length conversion to u32 clamped: {err}");
                32_768
            }
        };
        ModelCard {
            id: self.id.clone(),
            source: None,
            geometry: ModelGeometry {
                params_total,
                params_active,
                layers,
                max_context,
                quantisation,
                residency_class,
            },
            capabilities: flm_agent::capabilities::ModelCapabilities::local_default(
                flm_agent::TokenCount(max_ctx_u32),
            ),
            measurements: ModelMeasurements::Unmeasured,
            residency,
        }
    }
}

mod card;
pub use card::*;

fn default_unloaded_card(entry: &ModelEntry) -> ModelCard {
    ModelCard::from_entry(
        entry,
        ModelResidency::Unloaded,
        ModelMeasurements::Unmeasured,
        flm_agent::capabilities::ModelCapabilities::local_default(flm_agent::TokenCount(0)),
    )
}

fn sum_dir_regular_bytes_sync(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut sum = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(m) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if !m.file_type().is_symlink() {
            sum = sum.saturating_add(if m.is_dir() {
                sum_dir_regular_bytes_sync(&p)
            } else if m.is_file() {
                m.len()
            } else {
                0
            });
        }
    }
    sum
}

/// Constructs a [`ModelCard`] by inspecting a local `StrataPack`, `Gguf`, or `SafeTensors` directory (`L168.A.3`, `L191.A`).
///
/// # Errors
/// Returns [`ChatError`] if no valid pack metadata or `config.json` can be read or parsed.
pub fn model_card_from_directory(dir: &Path) -> Result<ModelCard, ChatError> {
    let id = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");
    if let Some(strata) = flm_get::inspect_local_strata_pack(dir) {
        let status = if strata.is_complete() {
            ModelStatus::Ready
        } else {
            ModelStatus::Failed
        };
        return Ok(default_unloaded_card(&ModelEntry::new(
            id,
            dir.to_path_buf(),
            status,
            strata.total_bytes,
            None,
        )));
    }
    let config_path = dir.join(FILE_CONFIG_JSON);
    if !config_path.is_file()
        && flm_get::CheckpointPackKind::from_local_path(dir)
            == Some(flm_get::CheckpointPackKind::Gguf)
    {
        let disk_bytes = match std::fs::metadata(dir) {
            Ok(m) if m.is_file() => m.len(),
            _ => sum_dir_regular_bytes_sync(dir),
        };
        return Ok(default_unloaded_card(&ModelEntry::new(
            id,
            dir.to_path_buf(),
            ModelStatus::Ready,
            disk_bytes,
            None,
        )));
    }
    let content = std::fs::read_to_string(&config_path).map_err(|err| ChatError::Io {
        details: format!("failed to read {}: {err}", config_path.display()),
    })?;
    ModelCard::from_config_json_and_dir(id, &content, Some(dir))
}

/// Recursively calculates disk usage for a directory by summing all file sizes.
///
/// # Errors
/// Returns [`ChatError::Io`] if directory traversal fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn calculate_dir_disk_usage(path: &Path) -> Result<u64, ChatError> {
    let exists = match tokio::fs::try_exists(path).await {
        Ok(exists) => exists,
        Err(err) => {
            tracing::warn!(
                "Failed checking path existence at {}: {err:?}",
                path.display()
            );
            false
        }
    };
    if !exists {
        return Ok(0);
    }

    let mut root = path.to_path_buf();
    let mut meta = tokio::fs::symlink_metadata(&root).await?;
    if meta.file_type().is_symlink() {
        // A symlinked model directory (side-loaded or on external storage) is measured by its
        // target; nested symlinks below stay skipped to avoid cycles and double counting.
        root = tokio::fs::canonicalize(&root).await?;
        meta = tokio::fs::symlink_metadata(&root).await?;
    }
    if meta.is_file() {
        return Ok(meta.len());
    }

    let mut total_bytes: u64 = 0;
    let mut dirs_to_visit = vec![root];

    while let Some(current_dir) = dirs_to_visit.pop() {
        let mut reader = match tokio::fs::read_dir(&current_dir).await {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!("failed reading directory {}: {err}", current_dir.display());
                continue;
            }
        };

        while let Some(entry) = reader.next_entry().await? {
            let entry_path = entry.path();
            let meta = match tokio::fs::symlink_metadata(&entry_path).await {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(
                        "failed inspecting symlink metadata for {}: {err}",
                        entry_path.display()
                    );
                    continue;
                }
            };
            if meta.file_type().is_symlink() {
                continue;
            }

            if meta.is_dir() {
                dirs_to_visit.push(entry_path);
            } else {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
    }

    Ok(total_bytes)
}

/// Recursively calculates disk usage for a directory by summing all file sizes (WASM fallback).
///
/// # Errors
/// Always returns `Ok(0)` on wasm32.
#[cfg(target_arch = "wasm32")]
pub async fn calculate_dir_disk_usage(_path: &Path) -> Result<u64, ChatError> {
    Ok(0)
}

/// Maximum reuse window for a completed catalogue scan before [`ModelCatalogue::scan_if_stale`]
/// walks the filesystem again.
pub const CATALOGUE_SCAN_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

/// Directory discovery scope for [`ModelCatalogue::scan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogueScanScope {
    /// Scan strictly `base_dir` (and its immediate parent for `.gguf` / sibling layouts),
    /// keeping explicit model roots and isolated workspaces hermetic.
    IsolatedBaseDir,
    /// Scan `base_dir` plus shared host fallback roots (`candidate_model_roots` and Android roots)
    /// when `ChatApp` is opened on the user's global shared store.
    SharedHostRoots,
}

/// Discovers installed models, parses architecture specifications, and validates readiness.
#[derive(Debug, Clone)]
pub struct ModelCatalogue {
    base_dir: PathBuf,
    scan_scope: CatalogueScanScope,
    models: HashMap<String, ModelEntry>,
    mutation_gen: u64,
    #[cfg(not(target_arch = "wasm32"))]
    last_scan_completed_at: Option<std::time::Instant>,
}

impl ModelCatalogue {
    /// Creates a new `ModelCatalogue` rooted strictly at `base_dir`.
    #[must_use]
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self::with_scan_scope(base_dir, CatalogueScanScope::IsolatedBaseDir)
    }

    /// Creates a `ModelCatalogue` rooted at `base_dir` with explicit [`CatalogueScanScope`].
    #[must_use]
    pub fn with_scan_scope(base_dir: impl Into<PathBuf>, scan_scope: CatalogueScanScope) -> Self {
        Self {
            base_dir: base_dir.into(),
            scan_scope,
            models: HashMap::new(),
            mutation_gen: 0,
            #[cfg(not(target_arch = "wasm32"))]
            last_scan_completed_at: None,
        }
    }

    /// Creates a `ModelCatalogue` rooted at `base_dir` that also discovers shared host model roots.
    #[must_use]
    pub fn with_shared_host_roots(base_dir: impl Into<PathBuf>) -> Self {
        Self::with_scan_scope(base_dir, CatalogueScanScope::SharedHostRoots)
    }

    /// Returns the configured [`CatalogueScanScope`] for this catalogue.
    #[must_use]
    pub const fn scan_scope(&self) -> CatalogueScanScope {
        self.scan_scope
    }

    /// Creates a new `ModelCatalogue` pre-populated with a single model in a given status.
    ///
    /// Useful for test harnesses, headless configurations, and mock runners.
    #[must_use]
    pub fn with_model(name: impl Into<String>, status: ModelStatus) -> Self {
        let name_str = name.into();
        let base = PathBuf::from(DIR_MODELS);
        let mut models = HashMap::new();
        let entry = ModelEntry::new(&name_str, base.join(&name_str), status, 0, None);
        models.insert(name_str, entry);
        Self {
            base_dir: base,
            scan_scope: CatalogueScanScope::IsolatedBaseDir,
            models,
            mutation_gen: 0,
            #[cfg(not(target_arch = "wasm32"))]
            last_scan_completed_at: None,
        }
    }

    /// Accesses the base models root directory.
    #[must_use]
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    fn find_owner_repo_entry(&self, owner: &str, repo: &str) -> Option<&ModelEntry> {
        let slash = format!("{owner}{OWNER_REPO_SEP_SLASH}{repo}");
        let dunder = format!("{owner}{OWNER_REPO_SEP_DUNDER}{repo}");
        let ddash = format!("{owner}{OWNER_REPO_SEP_DDASH}{repo}");
        for candidate in [&slash, &dunder, &ddash] {
            if let Some(exact) = self.models.get(candidate.as_str()) {
                return Some(exact);
            }
        }
        if let Some(found) = self.models.values().find(|e| {
            e.id.eq_ignore_ascii_case(&slash)
                || e.id.eq_ignore_ascii_case(&dunder)
                || e.id.eq_ignore_ascii_case(&ddash)
        }) {
            return Some(found);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(found_short_alias) = self.models.values().find(|e| {
            flm_get::resolve_short_alias(&e.id)
                .is_some_and(|resolved| resolved.eq_ignore_ascii_case(&slash))
        }) {
            return Some(found_short_alias);
        }
        None
    }

    /// Retrieves a catalogued model entry by identifier, matching exact IDs, case-insensitive IDs,
    /// owner-qualified canonical aliases (`owner/repo` <-> `owner__repo` <-> `owner--repo`),
    /// or `HuggingFace` `owner/name` repository identifiers without collapsing distinct owners.
    #[must_use]
    pub fn get_model(&self, id: &str) -> Option<&ModelEntry> {
        let trimmed = id.trim();
        if let Some(exact) = self.models.get(trimmed) {
            return Some(exact);
        }
        if let Some(found) = self
            .models
            .values()
            .find(|e| e.id.eq_ignore_ascii_case(trimmed))
        {
            return Some(found);
        }
        if Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
            && let Some(stem) = Path::new(trimmed).file_stem().and_then(|s| s.to_str())
            && let Some(found_stem) = self
                .models
                .values()
                .find(|e| e.id.eq_ignore_ascii_case(stem))
        {
            return Some(found_stem);
        }
        if let Some((owner, repo)) = parse_owner_repo_alias(trimmed)
            && let Some(found_alias) = self.find_owner_repo_entry(owner, repo)
        {
            return Some(found_alias);
        }
        #[cfg(not(target_arch = "wasm32"))]
        match flm_get::HubSource::parse(trimmed) {
            Ok(source) => {
                if let Some(found_qualified) =
                    self.find_owner_repo_entry(source.repo_id.owner(), source.repo_id.name())
                {
                    return Some(found_qualified);
                }
                let folder = source.repo_id.folder_name();
                if let Some(exact_folder) = self.models.get(folder) {
                    return Some(exact_folder);
                }
                if let Some(found_folder) = self
                    .models
                    .values()
                    .find(|e| e.id.eq_ignore_ascii_case(folder))
                {
                    return Some(found_folder);
                }
            }
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    trimmed,
                    "id is not a Hub repo slug in Catalogue::get_model"
                );
            }
        }
        None
    }

    /// Retrieves the status of a target model.
    #[must_use]
    pub fn get_status(&self, id: &str) -> ModelStatus {
        self.get_model(id)
            .map_or(ModelStatus::Failed, |entry| entry.status)
    }

    /// Returns `true` when the last completed scan is still within [`CATALOGUE_SCAN_CACHE_TTL`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn is_scan_fresh(&self) -> bool {
        self.last_scan_completed_at
            .is_some_and(|t| t.elapsed() < CATALOGUE_SCAN_CACHE_TTL)
    }

    /// Returns `true` on `wasm32` where filesystem catalogue scans are bypassed.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn is_scan_fresh(&self) -> bool {
        true
    }

    /// Immediately invalidates the scan TTL cache so the next [`Self::scan_if_stale`] re-scans disk.
    pub const fn invalidate_scan_cache(&mut self) {
        self.mutation_gen = self.mutation_gen.wrapping_add(1);
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.last_scan_completed_at = None;
        }
    }

    /// Monotonic mutation generation bumped on register/remove/prune/status updates.
    #[must_use]
    pub const fn mutation_gen(&self) -> u64 {
        self.mutation_gen
    }

    /// Sets or updates the status and message for a specific model ID.
    pub fn set_status(&mut self, id: &str, status: ModelStatus, message: Option<String>) {
        if let Some(entry) = self.models.get_mut(id) {
            entry.status = status;
            entry.status_message = message;
        } else {
            let Some(path) = synthesize_status_entry_path(&self.base_dir, id) else {
                tracing::warn!(
                    id,
                    "Refusing to register unsafe or traversal model ID in ModelCatalogue::set_status"
                );
                return;
            };
            self.models.insert(
                id.to_owned(),
                ModelEntry {
                    id: id.to_owned(),
                    path,
                    status,
                    disk_usage_bytes: 0,
                    spec: None,
                    status_message: message,
                },
            );
        }
        invalidate_geometry_extras(id);
        self.mutation_gen = self.mutation_gen.wrapping_add(1);
    }

    /// Registers a populated model entry into the catalogue and invalidates cached scan/geometry state.
    pub fn register_model(&mut self, entry: ModelEntry) {
        invalidate_geometry_extras(&entry.id);
        self.models.insert(entry.id.clone(), entry);
        self.invalidate_scan_cache();
    }

    /// Lists all currently registered model entries in deterministic priority order:
    /// ready models first, `DEFAULT_MODEL_NAME` (`edge0-8b`) prioritized, then ascending disk footprint and ID.
    #[must_use]
    pub fn list_models(&self) -> Vec<ModelEntry> {
        let mut list: Vec<ModelEntry> = self.models.values().cloned().collect();
        list.sort_by(|a, b| {
            let a_ready = a.status.is_ready();
            let b_ready = b.status.is_ready();
            let a_default = a.id.eq_ignore_ascii_case(DEFAULT_MODEL_NAME);
            let b_default = b.id.eq_ignore_ascii_case(DEFAULT_MODEL_NAME);
            let a_size = if a.disk_usage_bytes == 0 {
                u64::MAX
            } else {
                a.disk_usage_bytes
            };
            let b_size = if b.disk_usage_bytes == 0 {
                u64::MAX
            } else {
                b.disk_usage_bytes
            };
            b_ready
                .cmp(&a_ready)
                .then_with(|| b_default.cmp(&a_default))
                .then_with(|| a_size.cmp(&b_size))
                .then_with(|| a.id.to_ascii_lowercase().cmp(&b.id.to_ascii_lowercase()))
        });
        list
    }

    /// Removes a model from the in-memory catalogue, matching exact IDs, case-insensitive IDs, or Hub slugs.
    pub fn remove_model(&mut self, id: &str) -> Option<ModelEntry> {
        let key = self.get_model(id).map(|e| e.id.clone())?;
        let removed = self.models.remove(&key);
        invalidate_geometry_extras(id);
        invalidate_geometry_extras(&key);
        self.invalidate_scan_cache();
        removed
    }

    /// Deletes a managed on-disk checkpoint strictly inside canonicalized `base_dir` without
    /// following symlinks or deleting unmanaged external checkpoints or `base_dir` itself.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `entry.path` resolves to `base_dir` itself, or
    /// [`ChatError::Io`] if inspecting or removing a managed path fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn delete_entry_on_disk_safely(
        base_dir: &Path,
        entry: &ModelEntry,
    ) -> Result<(), ChatError> {
        download::delete_entry_on_disk_safely(base_dir, entry).await
    }

    /// Removes a model from the catalogue and safely deletes its managed files or symlink inside
    /// `self.base_dir`, preserving external checkpoints and symlink targets (`L191.A`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `entry.path` points at `self.base_dir`, or
    /// [`ChatError::Io`] if deleting the on-disk checkpoint fails (leaving the catalogue entry intact).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn prune_model(&mut self, id: &str) -> Result<Option<ModelEntry>, ChatError> {
        let Some(entry) = self.get_model(id).cloned() else {
            return Ok(None);
        };
        Self::delete_entry_on_disk_safely(&self.base_dir, &entry).await?;
        let removed = self.remove_model(&entry.id);
        invalidate_geometry_extras(id);
        self.invalidate_scan_cache();
        Ok(removed.or(Some(entry)))
    }

    /// Removes a model from the in-memory catalogue on `wasm32` (`L191.A`).
    ///
    /// # Errors
    /// Infallible on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    pub async fn prune_model(&mut self, id: &str) -> Result<Option<ModelEntry>, ChatError> {
        core::future::ready(()).await;
        Ok(self.remove_model(id))
    }

    /// Merges filesystem-scanned `entries` into `self` if no mutation occurred since `expected_gen`.
    ///
    /// Prunes vanished disk-backed `Ready` entries strictly inside `self.base_dir` that are no
    /// longer present in `scanned_entries`, while preserving active `Downloading`/`Repacking`
    /// entries, external/shared-root entries, and synthetic status-only entries.
    ///
    /// Returns `true` when applied, or `false` if a concurrent register/remove/prune invalidated
    /// `expected_gen` while the unlocked directory walk was running.
    pub fn apply_scanned_entries_if_gen_matches(
        &mut self,
        expected_gen: u64,
        scanned_entries: &[ModelEntry],
    ) -> bool {
        if self.mutation_gen != expected_gen {
            return false;
        }
        let scanned_ids: std::collections::HashSet<&str> =
            scanned_entries.iter().map(|e| e.id.as_str()).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let canon_base = match std::fs::canonicalize(&self.base_dir) {
            Ok(canon) => Some(canon),
            Err(err) => {
                tracing::trace!(
                    base_dir = %self.base_dir.display(),
                    error = %err,
                    "base_dir canonicalize skipped during apply_scanned_entries_if_gen_matches"
                );
                None
            }
        };
        let vanished_keys: Vec<String> = self
            .models
            .iter()
            .filter_map(|(key, existing)| {
                if scanned_ids.contains(key.as_str())
                    || existing.status != ModelStatus::Ready
                    || (existing.disk_usage_bytes == 0 && existing.spec.is_none())
                {
                    return None;
                }
                let in_raw_base =
                    existing.path.starts_with(&self.base_dir) && existing.path != self.base_dir;
                #[cfg(not(target_arch = "wasm32"))]
                let in_base = in_raw_base
                    || canon_base
                        .as_ref()
                        .is_some_and(|cb| existing.path.starts_with(cb) && existing.path != *cb);
                #[cfg(target_arch = "wasm32")]
                let in_base = in_raw_base;
                in_base.then(|| key.clone())
            })
            .collect();
        for key in vanished_keys {
            self.models.remove(&key);
            invalidate_geometry_extras(&key);
            tracing::debug!(
                id = %key,
                "Pruned vanished managed Ready model entry after catalogue scan"
            );
        }
        for model_entry in scanned_entries {
            if let Some(prev) = self
                .models
                .insert(model_entry.id.clone(), model_entry.clone())
            {
                if prev.path != model_entry.path
                    || prev.disk_usage_bytes != model_entry.disk_usage_bytes
                    || prev.status != model_entry.status
                {
                    invalidate_geometry_extras(&model_entry.id);
                }
                tracing::trace!(id = %prev.id, "Updated cached model entry");
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.last_scan_completed_at = Some(std::time::Instant::now());
        }
        true
    }

    /// Scans the base directory for model subdirectories, inspecting status markers and specs.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if directory scanning fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn scan(&mut self) -> Result<Vec<ModelEntry>, ChatError> {
        let expected_gen = self.mutation_gen;
        let scanned_entries = Self::scan_directory_entries(&self.base_dir, self.scan_scope).await?;
        let applied = self.apply_scanned_entries_if_gen_matches(expected_gen, &scanned_entries);
        tracing::trace!(
            applied,
            count = scanned_entries.len(),
            "Applied catalogue scan"
        );
        Ok(scanned_entries)
    }

    /// Scans the catalogue for models (WASM returns registered in-memory models).
    ///
    /// # Errors
    /// Returns [`ChatError`] if catalogue inspection fails (infallible on `wasm32`).
    #[cfg(target_arch = "wasm32")]
    pub async fn scan(&mut self) -> Result<Vec<ModelEntry>, ChatError> {
        core::future::ready(()).await;
        Ok(self.models.values().cloned().collect())
    }

    /// Returns the currently discovered models if a scan completed within
    /// [`CATALOGUE_SCAN_CACHE_TTL`], or performs a fresh [`Self::scan`] otherwise.
    ///
    /// # Errors
    /// Returns [`ChatError::Io`] if directory scanning fails.
    pub async fn scan_if_stale(&mut self) -> Result<Vec<ModelEntry>, ChatError> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.is_scan_fresh() {
            return Ok(self.list_models());
        }
        self.scan().await
    }
}

const EXT_GGUF: &str = "gguf";
const OWNER_REPO_SEP_SLASH: &str = "/";
const OWNER_REPO_SEP_DUNDER: &str = "__";
const OWNER_REPO_SEP_DDASH: &str = "--";

fn is_valid_owner_or_repo_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains("..")
        && !seg.contains('/')
        && !seg.contains('\\')
        && !seg.contains('\0')
}

fn parse_owner_repo_alias(raw: &str) -> Option<(&str, &str)> {
    for sep in [
        OWNER_REPO_SEP_SLASH,
        OWNER_REPO_SEP_DUNDER,
        OWNER_REPO_SEP_DDASH,
    ] {
        if let Some((owner, repo)) = raw.split_once(sep)
            && !repo.contains(sep)
            && is_valid_owner_or_repo_segment(owner)
            && is_valid_owner_or_repo_segment(repo)
        {
            return Some((owner, repo));
        }
    }
    None
}

fn synthesize_status_entry_path(base_dir: &Path, id: &str) -> Option<PathBuf> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }
    let mut has_parent_dir = false;
    let mut is_rooted = false;
    let mut has_normal = false;
    for comp in Path::new(trimmed).components() {
        match comp {
            std::path::Component::ParentDir => has_parent_dir = true,
            std::path::Component::RootDir | std::path::Component::Prefix(_) => is_rooted = true,
            std::path::Component::Normal(_) => has_normal = true,
            std::path::Component::CurDir => {}
        }
    }
    if has_parent_dir || !has_normal {
        return None;
    }
    if is_rooted {
        Some(PathBuf::from(trimmed))
    } else {
        Some(base_dir.join(trimmed))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod scan;
#[cfg(not(target_arch = "wasm32"))]
use scan::inspect_model_directory;

mod download;
pub use download::download_model_to_dir;
#[cfg(not(target_arch = "wasm32"))]
use download::load_model_spec;
#[cfg(not(target_arch = "wasm32"))]
pub use download::{
    download_model_to_dir_with_client, verify_downloaded_model_complete,
    verify_sharded_index_complete,
};
