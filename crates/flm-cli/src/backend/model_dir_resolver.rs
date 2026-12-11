//! Model directory path resolution and installed model auto-discovery (`L140.A.3`, `L140.D.1`).

use std::path::{Path, PathBuf};

use flm_common::Result;

/// Primary JSON configuration filename for model architecture and tensor definitions.
pub const FILE_CONFIG_JSON: &str = "config.json";
/// Alias marker filename pointing to a canonical model directory.
pub const FILE_ALIAS_MARKER: &str = ".flm_alias";
/// Clean onboarding error message reported when no local model is installed or configured.
pub const ERR_CONFIG_NOT_FOUND_PREFIX: &str =
    "No local model found. Run 'flm download qwen3.5-4b' or pass '--provider <name>'.";
/// Environment variable specifying custom models search directory.
pub const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";
/// XDG cache directory environment variable.
pub const ENV_XDG_CACHE_HOME: &str = "XDG_CACHE_HOME";
/// Home directory environment variable.
pub const ENV_HOME: &str = "HOME";
/// Windows user profile environment variable.
pub const ENV_USERPROFILE: &str = "USERPROFILE";
/// Android data directory environment variable.
pub const ENV_ANDROID_DATA: &str = "ANDROID_DATA";
/// External storage mount environment variable.
pub const ENV_EXTERNAL_STORAGE: &str = "EXTERNAL_STORAGE";
/// Android local storage subdirectory.
pub const ANDROID_LOCAL_SUBDIR: &str = "local";
/// Android temporary files subdirectory.
pub const ANDROID_TMP_SUBDIR: &str = "tmp";
/// Standard subfolder name for stored model weights.
pub const MODELS_SUBDIR: &str = "models";
/// Prefix identifying an explicit Hugging Face Hub source URI (`hf://owner/repo`).
pub const URI_PREFIX_HF: &str = "hf://";

const OFFLINE_ENABLED_VALUE: &str = "1";
const EXT_GGUF: &str = "gguf";
const FILE_OLLAMA_MODEL_GGUF: &str = "model.gguf";
const FILE_OLLAMA_DRAFT_GGUF: &str = "draft.gguf";
const FILE_OLLAMA_ADAPTER_GGUF: &str = "adapter.gguf";
const FILE_OLLAMA_MANIFEST_JSON: &str = "ollama_manifest.json";
const FILE_LEGACY_MANIFEST_JSON: &str = "manifest.json";
const SUBDIR_GGUF: &str = "gguf";
const SUBDIR_BLOBS: &str = "blobs";
const URI_PREFIX_OLLAMA: &str = "ollama://";
const URI_PREFIX_HTTP: &str = "http://";
const URI_PREFIX_HTTPS: &str = "https://";

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
}

fn is_auxiliary_gguf_name(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower == FILE_OLLAMA_DRAFT_GGUF
        || lower == FILE_OLLAMA_ADAPTER_GGUF
        || lower.ends_with("-draft.gguf")
        || lower.ends_with("_draft.gguf")
        || lower.ends_with("-mtp.gguf")
        || lower.ends_with("_mtp.gguf")
        || lower.ends_with("-adapter.gguf")
        || lower.ends_with("_adapter.gguf")
}

fn collect_primary_gguf_candidates_in_dir(dir: &Path) -> Vec<PathBuf> {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "Failed reading directory for GGUF lookup");
            return Vec::new();
        }
    };
    let mut primary = Vec::new();
    let mut auxiliary = Vec::new();
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(path = %dir.display(), error = %err, "Skipping unreadable entry in GGUF lookup");
                continue;
            }
        };
        let path = entry.path();
        if !path.is_file() || !is_gguf_path(&path) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || flm_get::hub::is_mmproj_file(name) {
            continue;
        }
        if is_auxiliary_gguf_name(name) {
            auxiliary.push(path);
        } else {
            primary.push(path);
        }
    }
    if primary.is_empty() {
        auxiliary
    } else {
        primary
    }
}

fn resolve_ollama_manifest_model_blob(dir: &Path) -> Option<PathBuf> {
    for manifest_name in [FILE_OLLAMA_MANIFEST_JSON, FILE_LEGACY_MANIFEST_JSON] {
        let manifest_path = dir.join(manifest_name);
        if !manifest_path.is_file() {
            continue;
        }
        let bytes = match std::fs::read(&manifest_path) {
            Ok(b) => b,
            Err(err) => {
                tracing::trace!(path = %manifest_path.display(), error = %err, "Failed reading Ollama manifest during GGUF resolution");
                continue;
            }
        };
        let manifest = match flm_get::OllamaManifest::parse(&bytes) {
            Ok(m) => m,
            Err(err) => {
                tracing::trace!(path = %manifest_path.display(), error = %err, "Ignoring non-Ollama manifest.json during GGUF resolution");
                continue;
            }
        };
        for layer in &manifest.layers {
            if matches!(layer.kind(), Ok(flm_get::OllamaLayerKind::Model)) {
                let hex = layer.sha256_hex().to_ascii_lowercase();
                if flm_get::is_valid_sha256_hex(&hex) {
                    let blob = dir.join(SUBDIR_BLOBS).join(format!("sha256-{hex}"));
                    if blob.is_file() {
                        return Some(blob);
                    }
                }
            }
        }
    }
    None
}

/// Resolves the primary loadable `.gguf` checkpoint file inside `dir` (`L190.A`).
///
/// Supports single-file GGUF folders, multi-shard `00001-of-0000N.gguf` layouts, `gguf/`
/// subdirectories, and `ollama://` pulled directories (excluding standalone `mmproj-*.gguf` files).
#[must_use]
pub fn resolve_primary_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let direct_ollama_model = dir.join(FILE_OLLAMA_MODEL_GGUF);
    if direct_ollama_model.is_file() {
        return Some(direct_ollama_model);
    }

    let mut candidates = collect_primary_gguf_candidates_in_dir(dir);
    if candidates.is_empty() {
        let nested = dir.join(SUBDIR_GGUF);
        if nested.is_dir() {
            candidates = collect_primary_gguf_candidates_in_dir(&nested);
        }
    }
    if candidates.is_empty() {
        return resolve_ollama_manifest_model_blob(dir);
    }

    let path_strings: Vec<String> = candidates
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if let Some(best_quant) =
        flm_get::hub::recommend_gguf_quant_from_paths(path_strings.iter().map(String::as_str))
    {
        let best_norm = best_quant.to_ascii_uppercase().replace('-', "_");
        let matching: Vec<PathBuf> = candidates
            .iter()
            .filter(|p| {
                flm_get::hub::extract_quant_tag(&p.to_string_lossy())
                    .is_some_and(|tag| tag.to_ascii_uppercase().replace('-', "_") == best_norm)
            })
            .cloned()
            .collect();
        if !matching.is_empty() {
            candidates = matching;
        }
    }

    candidates.sort_by(|a, b| {
        let idx_a = flm_get::hub::extract_shard_index(&a.to_string_lossy());
        let idx_b = flm_get::hub::extract_shard_index(&b.to_string_lossy());
        match (idx_a, idx_b) {
            (Some(ia), Some(ib)) => ia.cmp(&ib).then_with(|| a.cmp(b)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.cmp(b),
        }
    });
    candidates.into_iter().next()
}

/// Returns `true` when `dir` contains at least one loadable primary `.gguf` checkpoint (`L190.A`).
#[must_use]
pub fn has_gguf_weights_in_dir(dir: &Path) -> bool {
    resolve_primary_gguf_in_dir(dir).is_some()
}

fn dir_has_any_mmproj_gguf(dir: &Path) -> bool {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "Failed reading directory during mmproj check");
            return false;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(path = %dir.display(), error = %err, "Skipping unreadable entry during mmproj check");
                continue;
            }
        };
        let path = entry.path();
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
            && flm_get::hub::is_mmproj_file(name)
        {
            return true;
        }
    }
    false
}

fn is_safe_relative_target(raw: &str) -> bool {
    let path = Path::new(raw);
    !raw.is_empty()
        && !path.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
}

fn resolve_explicit_path_or_alias_in_workdir(raw: &str, workdir: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped_rev = trimmed.split_once('@').map_or(trimmed, |(base, _)| base);
    let direct_path = Path::new(stripped_rev);
    let resolved_direct = if direct_path.is_absolute() {
        direct_path.to_path_buf()
    } else {
        workdir.join(direct_path)
    };
    if (resolved_direct.is_file() && is_gguf_path(&resolved_direct))
        || resolved_direct.join(FILE_CONFIG_JSON).exists()
        || has_gguf_weights_in_dir(&resolved_direct)
    {
        return Some(resolved_direct);
    }
    if is_safe_relative_target(stripped_rev) {
        let workdir_models = workdir.join(MODELS_SUBDIR).join(stripped_rev);
        if (workdir_models.is_file() && is_gguf_path(&workdir_models))
            || workdir_models.join(FILE_CONFIG_JSON).exists()
            || has_gguf_weights_in_dir(&workdir_models)
        {
            return Some(workdir_models);
        }
    }
    resolve_named_model_in_roots(stripped_rev, Some(&workdir.join(MODELS_SUBDIR)))
}

/// Resolves a configured local model from `agent.toml` / `agent.local.toml` in `workdir` (`[backends.local].model_path` or `[backends.local].default_model`).
#[must_use]
pub fn resolve_configured_local_model_dir_in(workdir: &Path) -> Option<PathBuf> {
    let loaded = match flm_config::ConfigLoader::new().with_workdir(workdir).load() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::debug!(error = %err, workdir = %workdir.display(), "Skipping malformed config during resolve_model_dir");
            return None;
        }
    };
    if !loaded.config.backends.local.enabled {
        return None;
    }
    if let Some(ref model_path) = loaded.config.backends.local.model_path
        && let Some(found) = resolve_explicit_path_or_alias_in_workdir(model_path, workdir)
    {
        return Some(found);
    }
    if let Some(ref default_model) = loaded.config.backends.local.default_model
        && let Some(found) = resolve_explicit_path_or_alias_in_workdir(default_model, workdir)
    {
        return Some(found);
    }
    None
}

/// Resolves a model directory path in `workdir`.
#[must_use]
pub fn resolve_model_dir_in(model_dir: &Path, workdir: &Path) -> PathBuf {
    if (model_dir.is_file() && is_gguf_path(model_dir))
        || model_dir.join(FILE_CONFIG_JSON).exists()
        || has_gguf_weights_in_dir(model_dir)
    {
        return model_dir.to_path_buf();
    }

    let raw_str = model_dir.to_string_lossy();
    if raw_str.starts_with("http://") || raw_str.starts_with("https://") {
        return model_dir.to_path_buf();
    }
    let is_auto_pick = raw_str.is_empty() || raw_str == "." || raw_str.eq_ignore_ascii_case("auto");
    if is_auto_pick {
        if let Some(configured) = resolve_configured_local_model_dir_in(workdir) {
            tracing::debug!(
                path = %configured.display(),
                "Resolved local model directory from agent.toml"
            );
            return configured;
        }
        if let Some(auto_picked) = auto_pick_installed_model_dir_in_roots(&candidate_model_roots(
            Some(&workdir.join(MODELS_SUBDIR)),
        )) {
            tracing::debug!(
                path = %auto_picked.display(),
                "Auto-picked installed model directory"
            );
            return auto_picked;
        }
    }

    let marker_path = model_dir.join(FILE_ALIAS_MARKER);
    if marker_path.is_file()
        && let Ok(target_raw) = std::fs::read_to_string(&marker_path)
    {
        let target_trimmed = target_raw.trim();
        if is_safe_relative_target(target_trimmed) {
            let candidate = model_dir.parent().map_or_else(
                || PathBuf::from(target_trimmed),
                |parent| parent.join(target_trimmed),
            );
            if candidate.exists() {
                return candidate;
            }
        }
    }

    let workdir_models = workdir.join(MODELS_SUBDIR);
    let extra_parent = model_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
        .or(Some(workdir_models.as_path()));
    let lookup_key = raw_str.trim();
    if !is_auto_pick && let Some(found) = resolve_named_model_in_roots(lookup_key, extra_parent) {
        return found;
    }
    if let Some(name) = model_dir.file_name().and_then(|s| s.to_str())
        && let Some(found) = resolve_named_model_in_roots(name, extra_parent)
    {
        return found;
    }

    model_dir.to_path_buf()
}

fn pull_hf_source_blocking(
    source: flm_get::HubSource,
    quant_tag: Option<String>,
    models_root: PathBuf,
) -> std::result::Result<PathBuf, String> {
    let join_handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| format!("failed building tokio runtime for hf:// pull: {err}"))?;
        let client = flm_get::HubClient::new();
        rt.block_on(client.download_model_with_quant_cancel(
            &source,
            quant_tag.as_deref(),
            &models_root,
            None,
            flm_get::DownloadCancel::never(),
            |progress| {
                tracing::debug!(?progress, "hf:// on-demand model pull progress");
            },
        ))
        .map(|(dir, _selected)| dir)
        .map_err(|err| err.to_string())
    });
    match join_handle.join() {
        Ok(res) => res,
        Err(panic_payload) => {
            let detail = panic_payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| panic_payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unknown panic");
            Err(format!("hf:// model pull worker thread panicked: {detail}"))
        }
    }
}

fn is_offline_env_enabled() -> bool {
    for env_key in [
        flm_get::constants::ENV_FLM_OFFLINE,
        flm_get::constants::ENV_HF_HUB_OFFLINE,
    ] {
        match std::env::var(env_key) {
            Ok(val) => {
                let trimmed = val.trim();
                if trimmed == OFFLINE_ENABLED_VALUE || trimmed.eq_ignore_ascii_case("true") {
                    return true;
                }
            }
            Err(err) => {
                tracing::trace!(env = env_key, error = %err, "Offline env var not set");
            }
        }
    }
    false
}

/// Classifies whether `requested_model_dir` designates a pullable Hugging Face Hub source and
/// extracts any optional `:QUANT` suffix via [`flm_get::hub::split_hf_source_and_quant`] (`L190.A`).
///
/// Accepts `hf://owner/repo[:QUANT]`, `https://huggingface.co/owner/repo`,
/// `owner/repo[@rev][:QUANT]`, and registered short aliases or cached Hub models while excluding
/// local filesystem paths and `ollama://` URIs.
#[must_use]
pub fn parse_pullable_hub_source(
    requested_model_dir: &Path,
) -> Option<(flm_get::HubSource, Option<String>)> {
    if requested_model_dir.is_absolute() {
        return None;
    }
    let raw_cow = requested_model_dir.to_string_lossy();
    let raw = raw_cow.trim();
    if raw.is_empty()
        || raw == "."
        || raw == ".."
        || raw.eq_ignore_ascii_case("auto")
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with(URI_PREFIX_OLLAMA)
        || raw.contains('\\')
        || requested_model_dir
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF))
    {
        return None;
    }

    if flm_get::resolve_dynamic_repo_id(raw).is_some()
        || raw.starts_with(URI_PREFIX_HF)
        || raw.starts_with(URI_PREFIX_HTTPS)
        || raw.starts_with(URI_PREFIX_HTTP)
    {
        return match flm_get::hub::split_hf_source_and_quant(raw) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::warn!(uri = %raw, error = %err, "Invalid Hub model URI or alias");
                None
            }
        };
    }

    let stripped_quant = raw.split_once(':').map_or(raw, |(base, _)| base);
    let stripped_rev = stripped_quant
        .split_once('@')
        .map_or(stripped_quant, |(base, _)| base);
    let (owner, repo) = stripped_rev.split_once('/')?;
    if repo.contains('/')
        || owner.eq_ignore_ascii_case(MODELS_SUBDIR)
        || owner.eq_ignore_ascii_case("target")
        || Path::new(owner).is_dir()
    {
        return None;
    }
    match flm_get::hub::split_hf_source_and_quant(raw) {
        Ok(parsed) => Some(parsed),
        Err(err) => {
            tracing::trace!(target_str = %raw, error = %err, "Target is not a valid owner/repo HubSource");
            None
        }
    }
}

/// Returns `resolved_model_dir` when `config.json` or primary `.gguf` weights exist locally, or
/// pulls a Hugging Face source on demand using single-quant GGUF scoping (`L190.A`).
///
/// Supports `hf://owner/repo[:QUANT]`, `owner/repo[:QUANT]`, Hub URLs, and registered short
/// aliases when online.
#[must_use]
pub fn ensure_or_pull_hf_model_dir(
    requested_model_dir: &Path,
    resolved_model_dir: &Path,
) -> PathBuf {
    if (resolved_model_dir.is_file() && is_gguf_path(resolved_model_dir))
        || resolved_model_dir.join(FILE_CONFIG_JSON).exists()
        || has_gguf_weights_in_dir(resolved_model_dir)
        || is_offline_env_enabled()
    {
        return resolved_model_dir.to_path_buf();
    }
    let Some((source, quant_tag)) = parse_pullable_hub_source(requested_model_dir) else {
        return resolved_model_dir.to_path_buf();
    };
    let models_root = candidate_model_roots(None)
        .into_iter()
        .next()
        .unwrap_or_else(|| flm_config::resolve_shared_store_dir(None).join(MODELS_SUBDIR));
    tracing::info!(
        repo = %source.repo_id,
        quant = quant_tag.as_deref().unwrap_or("auto"),
        dest = %models_root.display(),
        "Pulling missing Hugging Face model repository on demand"
    );
    match pull_hf_source_blocking(source, quant_tag, models_root) {
        Ok(downloaded_dir) => downloaded_dir,
        Err(err) => {
            tracing::warn!(
                requested = %requested_model_dir.display(),
                error = %err,
                "On-demand Hugging Face model pull failed"
            );
            resolved_model_dir.to_path_buf()
        }
    }
}

/// Resolves a model directory path.
///
/// Follows `agent.toml` / `agent.local.toml` (`[backends.local].model_path` and `default_model`),
/// `.flm_alias` markers, short aliases (`qwen3.5-4b`, `edge0-8b`, `edge0-35b`, etc.),
/// `models/<name>` or `~/.cache/flm/models/<name>` subdirectories, or auto-picks the best installed
/// model when `model_dir` is `.` or `auto`.
#[must_use]
pub fn resolve_model_dir(model_dir: &Path) -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|err| {
        tracing::trace!(error = %err, "Failed reading current_dir in resolve_model_dir");
        PathBuf::from(".")
    });
    resolve_model_dir_in(model_dir, &cwd)
}

/// Formats an actionable missing-model error message without leaking raw `"config.json not found in ."`.
#[must_use]
pub fn format_missing_model_config_error(
    requested_model_dir: &Path,
    resolved_model_dir: &Path,
) -> String {
    let raw_str = requested_model_dir.to_string_lossy();
    let is_auto_pick = raw_str.is_empty() || raw_str == "." || raw_str.eq_ignore_ascii_case("auto");
    if is_auto_pick {
        ERR_CONFIG_NOT_FOUND_PREFIX.to_owned()
    } else {
        format!(
            "Model '{}' not found locally (checked '{}'). Run 'flm download {}' or pass '--provider <name>'.",
            requested_model_dir.display(),
            resolved_model_dir.display(),
            requested_model_dir.display()
        )
    }
}

/// Priority order of first-party short aliases checked before generic directory fallback in [`auto_pick_installed_model_dir_in_roots`].
pub const PREFERRED_AUTO_MODELS: &[&str] = &[
    flm_get::constants::SHORT_ALIAS_8B,
    flm_get::constants::SHORT_ALIAS_QWEN35_4B,
    flm_get::constants::SHORT_ALIAS_QWEN35_2B,
    flm_get::constants::SHORT_ALIAS_QWEN35_0_8B,
    flm_get::constants::SHORT_ALIAS_35B,
];

const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const FILE_MODEL_SAFETENSORS_INDEX: &str = "model.safetensors.index.json";
const EXT_SAFETENSORS: &str = "safetensors";

/// Discovers candidate model search root directories across `extra_parent`, shared roots, and storage mount points.
#[must_use]
pub fn candidate_model_roots(extra_parent: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dir.as_os_str().is_empty() && dir.is_dir() && !roots.contains(&dir) {
            roots.push(dir);
        }
    };

    if let Some(env_dir) = std::env::var_os(ENV_FLM_MODELS_DIR).filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(env_dir));
        if let Some(parent) = extra_parent {
            push_unique(parent.to_path_buf());
        }
        return roots;
    }

    if let Some(parent) = extra_parent {
        push_unique(parent.to_path_buf());
        for extra_root in flm_chat::catalogue::candidate_model_roots(parent) {
            push_unique(extra_root);
        }
    }

    let start = std::env::current_dir().unwrap_or_else(|err| {
        tracing::trace!(error = %err, "Failed to probe current_dir for candidate_model_roots");
        PathBuf::from(".")
    });
    for shared_root in flm_chat::catalogue::candidate_model_roots(&start) {
        push_unique(shared_root);
    }

    if let Some(xdg_cache) = std::env::var_os(ENV_XDG_CACHE_HOME).filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(xdg_cache).join("flm").join(MODELS_SUBDIR));
    }
    push_unique(std::env::temp_dir().join(MODELS_SUBDIR));
    if let Some(android_data) = std::env::var_os(ENV_ANDROID_DATA).filter(|v| !v.is_empty()) {
        push_unique(
            PathBuf::from(android_data)
                .join(ANDROID_LOCAL_SUBDIR)
                .join(ANDROID_TMP_SUBDIR)
                .join(MODELS_SUBDIR),
        );
    }
    if let Some(ext_storage) = std::env::var_os(ENV_EXTERNAL_STORAGE).filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(ext_storage).join(MODELS_SUBDIR));
    }
    roots
}

fn resolve_named_gguf_in_roots(name: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let ollama_candidates = flm_get::ollama::ollama_candidate_dir_names(trimmed);
    let hub_candidates = flm_get::candidate_folder_names(trimmed);
    let mut candidates = Vec::new();
    let prefer_ollama_first = trimmed.starts_with(URI_PREFIX_OLLAMA) || trimmed.contains(':');
    let (first, second) = if prefer_ollama_first {
        (&ollama_candidates, &hub_candidates)
    } else {
        (&hub_candidates, &ollama_candidates)
    };
    for cand in first.iter().chain(second.iter()) {
        if !candidates.contains(cand) {
            candidates.push(cand.clone());
        }
    }
    if !candidates.iter().any(|c| c.eq_ignore_ascii_case(trimmed)) {
        candidates.push(trimmed.to_owned());
    }
    for root in roots {
        for cand in &candidates {
            if !is_safe_relative_target(cand) {
                continue;
            }
            let dir_path = root.join(cand);
            if has_gguf_weights_in_dir(&dir_path) {
                return Some(dir_path);
            }
            let file_path = root.join(format!("{cand}.{EXT_GGUF}"));
            if file_path.is_file() {
                return Some(file_path);
            }
        }
        let entries = match std::fs::read_dir(root) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable root during GGUF name lookup");
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable entry during GGUF name lookup");
                    continue;
                }
            };
            let path = entry.path();
            if path.is_dir()
                && let Some(dir_name) = path.file_name().and_then(|s| s.to_str())
                && candidates.iter().any(|c| dir_name.eq_ignore_ascii_case(c))
                && has_gguf_weights_in_dir(&path)
            {
                return Some(path);
            }
        }
    }
    None
}

/// Matches a model alias or repo slug against discovered candidate root folders.
#[must_use]
pub fn resolve_named_model_in_roots(name: &str, extra_parent: Option<&Path>) -> Option<PathBuf> {
    let roots = candidate_model_roots(extra_parent);
    flm_chat::catalogue::resolve_named_model_in_roots(Path::new(name), &roots)
        .or_else(|| resolve_named_gguf_in_roots(name, &roots))
}

pub(crate) fn has_any_safetensors_in_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join(FILE_MODEL_SAFETENSORS).is_file()
        || dir.join(FILE_MODEL_SAFETENSORS_INDEX).is_file()
    {
        return true;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "Failed reading model dir for safetensors check");
            return false;
        }
    };
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                if entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
                {
                    return true;
                }
            }
            Err(err) => {
                tracing::trace!(path = %dir.display(), error = %err, "Skipping unreadable entry during safetensors check");
            }
        }
    }
    false
}

fn has_safetensors_weights(dir: &Path) -> bool {
    flm_chat::catalogue::has_valid_model_config(dir) && has_any_safetensors_in_dir(dir)
}

fn is_standalone_primary_gguf_file(path: &Path) -> bool {
    path.is_file()
        && is_gguf_path(path)
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| {
                !name.starts_with('.')
                    && !flm_get::hub::is_mmproj_file(name)
                    && !is_auxiliary_gguf_name(name)
            })
}

fn has_supported_model_weights(path: &Path) -> bool {
    has_safetensors_weights(path)
        || has_gguf_weights_in_dir(path)
        || is_standalone_primary_gguf_file(path)
        || flm_get::classify_local_checkpoint_kind(path).is_some()
}

/// Auto-selects the best installed model directory inside `roots`, checking [`PREFERRED_AUTO_MODELS`]
/// first and falling back to any valid installed model directory sorted by name.
#[must_use]
pub fn auto_pick_installed_model_dir_in_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    for alias in PREFERRED_AUTO_MODELS {
        if let Some(resolved) =
            flm_chat::catalogue::resolve_named_model_in_roots(Path::new(alias), roots)
            && has_supported_model_weights(&resolved)
        {
            return Some(resolved);
        }
    }

    let mut fallback_dirs: Vec<(String, PathBuf)> = Vec::new();
    for root in roots {
        let entries = match std::fs::read_dir(root) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable root in auto_pick_installed_model_dir_in_roots");
                continue;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::trace!(root = %root.display(), error = %err, "Skipping unreadable entry in auto_pick_installed_model_dir_in_roots");
                    continue;
                }
            };
            let path = entry.path();
            if !has_supported_model_weights(&path) {
                continue;
            }
            let Some(dir_name) = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_ascii_lowercase)
            else {
                continue;
            };
            if !fallback_dirs.iter().any(|(_, existing)| existing == &path) {
                fallback_dirs.push((dir_name, path));
            }
        }
    }
    fallback_dirs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    fallback_dirs.into_iter().next().map(|(_, path)| path)
}

/// Auto-selects the best installed model directory across candidate roots based on priority and name order.
#[must_use]
pub fn auto_pick_installed_model_dir() -> Option<PathBuf> {
    let roots = candidate_model_roots(None);
    auto_pick_installed_model_dir_in_roots(&roots)
}

/// Validates that a targeted GGUF directory contains loadable primary model weights (not only a
/// standalone multimodal projector `mmproj-*.gguf`) (`L140.D.1`, `L190.A`).
///
/// Direct `.gguf` files, GGUF directories with primary model weights, and `SafeTensors` checkpoints
/// all pass validation cleanly.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if a directory contains only `mmproj-*.gguf` projector
/// file(s) with no primary model `.gguf` or `.safetensors` weights.
pub fn validate_not_unsupported_gguf(raw_path: &Path, resolved_path: &Path) -> Result<()> {
    if is_gguf_path(raw_path) || is_gguf_path(resolved_path) {
        return Ok(());
    }

    let dir_to_check = if resolved_path.is_dir() {
        Some(resolved_path)
    } else if raw_path.is_dir() {
        Some(raw_path)
    } else {
        None
    };

    if let Some(dir) = dir_to_check
        && !has_any_safetensors_in_dir(dir)
        && resolve_primary_gguf_in_dir(dir).is_none()
        && dir_has_any_mmproj_gguf(dir)
    {
        return Err(flm_common::Error::Config(format!(
            "GGUF directory '{}' contains only multimodal projector (mmproj) files and no primary model weights",
            dir.display()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_model_dir_rejects_traversal_in_flm_alias() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let outside_dir = tmp.path().join("outside-secret");
        std::fs::create_dir_all(&outside_dir).expect("create outside dir");
        std::fs::write(outside_dir.join(FILE_CONFIG_JSON), b"{}").expect("write outside config");

        let models_root = tmp.path().join("models");
        let alias_dir = models_root.join("evil-alias");
        std::fs::create_dir_all(&alias_dir).expect("create alias dir");
        std::fs::write(alias_dir.join(FILE_ALIAS_MARKER), "../outside-secret\n")
            .expect("write traversal marker");

        assert_eq!(resolve_model_dir(&alias_dir), alias_dir);
    }

    #[test]
    fn auto_pick_installed_model_dir_in_roots_prefers_flagship_then_arbitrary_sorted() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let root = tmp.path().join("models");
        let arb_b = root.join("zeta-custom-model");
        let arb_a = root.join("alpha-custom-model");
        for dir in [&arb_b, &arb_a] {
            std::fs::create_dir_all(dir).expect("create custom model dir");
            std::fs::write(dir.join(FILE_CONFIG_JSON), b"{}").expect("write config.json");
            std::fs::write(dir.join("model.safetensors"), b"stub").expect("write safetensors");
        }
        let roots = vec![root.clone()];
        assert_eq!(auto_pick_installed_model_dir_in_roots(&roots), Some(arb_a));

        let preferred_dir = root.join(flm_get::constants::SHORT_ALIAS_QWEN35_4B);
        std::fs::create_dir_all(&preferred_dir).expect("create preferred model dir");
        std::fs::write(preferred_dir.join(FILE_CONFIG_JSON), b"{}").expect("write config.json");
        std::fs::write(preferred_dir.join("model.safetensors"), b"stub")
            .expect("write safetensors");
        assert_eq!(
            auto_pick_installed_model_dir_in_roots(&roots),
            Some(preferred_dir)
        );
    }

    #[test]
    fn resolve_model_dir_in_resolves_hf_uri_against_workdir_models() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let model_dir = tmp.path().join(MODELS_SUBDIR).join("Qwen3.5-0.8B-MLX-4bit");
        std::fs::create_dir_all(&model_dir).expect("create workdir model dir");
        std::fs::write(model_dir.join(FILE_CONFIG_JSON), b"{}").expect("write config.json");

        assert_eq!(
            resolve_model_dir_in(
                Path::new("hf://mlx-community/Qwen3.5-0.8B-MLX-4bit"),
                tmp.path(),
            ),
            model_dir
        );
    }

    #[test]
    fn ensure_or_pull_hf_model_dir_returns_existing_and_parses_repos_and_aliases() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let existing_dir = tmp.path().join("models").join("Qwen3.5-0.8B-MLX-4bit");
        std::fs::create_dir_all(&existing_dir).expect("create existing dir");
        std::fs::write(existing_dir.join(FILE_CONFIG_JSON), b"{}").expect("write config.json");

        assert_eq!(
            ensure_or_pull_hf_model_dir(
                Path::new("hf://mlx-community/Qwen3.5-0.8B-MLX-4bit"),
                &existing_dir,
            ),
            existing_dir
        );

        // Existing GGUF-only directory (no config.json) must short-circuit without pulling
        let existing_gguf_dir = tmp.path().join("models").join("Qwen3.8-27B-GGUF");
        std::fs::create_dir_all(&existing_gguf_dir).expect("create existing gguf dir");
        std::fs::write(existing_gguf_dir.join("Qwen3.8-27B-Q4_K_M.gguf"), b"GGUF")
            .expect("write gguf stub");
        assert_eq!(
            ensure_or_pull_hf_model_dir(
                Path::new("hf://unsloth/Qwen3.8-27B-GGUF:Q4_K_M"),
                &existing_gguf_dir,
            ),
            existing_gguf_dir
        );

        let missing_plain = tmp.path().join("missing-local-model");
        assert_eq!(
            ensure_or_pull_hf_model_dir(&missing_plain, &missing_plain),
            missing_plain
        );

        // Pullable Hugging Face targets: hf:// URI, https:// URL, owner/repo[@rev][:QUANT], and short aliases
        assert_eq!(
            parse_pullable_hub_source(Path::new("hf://Qwen/Qwen3-4B"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some(("Qwen/Qwen3-4B".to_owned(), None))
        );
        assert_eq!(
            parse_pullable_hub_source(Path::new("hf://unsloth/Qwen3.8-27B-GGUF:Q4_K_M"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some((
                "unsloth/Qwen3.8-27B-GGUF".to_owned(),
                Some("Q4_K_M".to_owned())
            ))
        );
        assert_eq!(
            parse_pullable_hub_source(Path::new("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some((
                "unsloth/Qwen3.8-27B-GGUF".to_owned(),
                Some("UD-Q4_K_XL".to_owned())
            ))
        );
        assert_eq!(
            parse_pullable_hub_source(Path::new("Qwen/Qwen3-4B@main"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some(("Qwen/Qwen3-4B".to_owned(), None))
        );
        assert_eq!(
            parse_pullable_hub_source(Path::new("qwen3.5-0.8b"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some((flm_get::constants::ALIAS_REPO_QWEN35_0_8B.to_owned(), None))
        );
        assert_eq!(
            parse_pullable_hub_source(Path::new("edge0-8b"))
                .map(|(s, q)| (s.repo_id.to_string(), q)),
            Some((flm_get::constants::ALIAS_REPO_8B.to_owned(), None))
        );

        // Non-Hub local filesystem targets and ollama:// URIs must NOT trigger HF network pulls
        assert!(parse_pullable_hub_source(Path::new(".")).is_none());
        assert!(parse_pullable_hub_source(Path::new("auto")).is_none());
        assert!(parse_pullable_hub_source(Path::new("./local/repo")).is_none());
        assert!(parse_pullable_hub_source(Path::new("/abs/local/repo")).is_none());
        assert!(parse_pullable_hub_source(Path::new("models/missing-model")).is_none());
        assert!(parse_pullable_hub_source(Path::new("target/non_existent_model_dir_1")).is_none());
        assert!(parse_pullable_hub_source(Path::new("missing-local-folder")).is_none());
        assert!(parse_pullable_hub_source(Path::new("ollama://gemma4:e4b")).is_none());
    }

    #[test]
    fn resolve_named_gguf_isolates_ollama_tags_and_resolves_latest() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let root = tmp.path().join(MODELS_SUBDIR);

        let small_tag_dir = root.join(flm_get::ollama::ollama_local_dir_name(
            "gemma4",
            Some("e4b"),
        ));
        let large_tag_dir = root.join(flm_get::ollama::ollama_local_dir_name(
            "gemma4",
            Some("26b"),
        ));
        let default_tag_dir = root.join(flm_get::ollama::ollama_local_dir_name(
            "gemma4",
            Some("latest"),
        ));
        assert_ne!(small_tag_dir, large_tag_dir);
        assert_ne!(small_tag_dir, default_tag_dir);
        for dir in [&small_tag_dir, &large_tag_dir, &default_tag_dir] {
            std::fs::create_dir_all(dir).expect("create ollama dir");
            std::fs::write(dir.join(FILE_OLLAMA_MODEL_GGUF), b"GGUF").expect("write model.gguf");
        }

        let roots = vec![root];
        assert_eq!(
            resolve_named_gguf_in_roots("gemma4:e4b", &roots),
            Some(small_tag_dir.clone())
        );
        assert_eq!(
            resolve_named_gguf_in_roots("ollama://gemma4:e4b", &roots),
            Some(small_tag_dir)
        );
        assert_eq!(
            resolve_named_gguf_in_roots("gemma4:26b", &roots),
            Some(large_tag_dir)
        );
        assert_eq!(
            resolve_named_gguf_in_roots("gemma4:latest", &roots),
            Some(default_tag_dir.clone())
        );
        assert_eq!(
            resolve_named_gguf_in_roots("gemma4", &roots),
            Some(default_tag_dir)
        );
    }

    #[test]
    fn auto_pick_installed_model_dir_accepts_gguf_and_strata_preferred_models() {
        let tmp = tempfile::tempdir().expect("create tempdir");
        let root = tmp.path().join(MODELS_SUBDIR);

        // Preferred alias directory containing only a GGUF checkpoint (no .safetensors).
        let pref_gguf = root.join(PREFERRED_AUTO_MODELS[0]);
        std::fs::create_dir_all(&pref_gguf).expect("create preferred gguf dir");
        std::fs::write(pref_gguf.join("model-q4.gguf"), b"GGUF").expect("write gguf");
        let other_dir = root.join("aaa-other-model");
        std::fs::create_dir_all(&other_dir).expect("create other dir");
        std::fs::write(other_dir.join("model.gguf"), b"GGUF").expect("write other gguf");

        let picked = auto_pick_installed_model_dir_in_roots(std::slice::from_ref(&root));
        assert_eq!(
            picked,
            Some(pref_gguf),
            "PREFERRED_AUTO_MODELS must match installed GGUF checkpoints, not only .safetensors"
        );

        // StrataPack directory inside a clean root must also be accepted by auto_pick.
        let strata_root = tmp.path().join("strata_models");
        let strata_dir = strata_root.join(PREFERRED_AUTO_MODELS[0]);
        std::fs::create_dir_all(&strata_dir).expect("create strata dir");
        for req in [
            "index.txt",
            "native_experts.txt",
            "model-skeleton.gguf",
            "experts.bin",
        ] {
            std::fs::write(strata_dir.join(req), b"x").expect("write strata file");
        }
        let picked_strata = auto_pick_installed_model_dir_in_roots(&[strata_root]);
        assert_eq!(
            picked_strata,
            Some(strata_dir),
            "PREFERRED_AUTO_MODELS must match installed StrataPack checkpoints"
        );
    }
}
