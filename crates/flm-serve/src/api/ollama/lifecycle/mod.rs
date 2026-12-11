//! Ollama model lifecycle, residency tracking, and policy-gated experimental web endpoints.
//!
//! Covers `POST /api/create`, `POST /api/copy`, `DELETE /api/delete`, `keep_alive` residency
//! tracking for `GET /api/ps`, and policy-gated experimental web tools
//! (`POST /api/experimental/web_search`, `POST /api/experimental/web_fetch`).
//! Enforces `docs/design/llama_cpp_parity.md` §6.1, §6.3 (`L137.F.2`).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, RwLock},
    time::SystemTime,
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use flm_agent::tools::WebSearchProvider;
use flm_safetensors::ModelfileSpec;
use sha2::{Digest, Sha256};

mod web_tools;
#[cfg(test)]
mod web_tools_tests;
pub use web_tools::{handle_experimental_web_fetch, handle_experimental_web_search};

#[cfg(any(test, debug_assertions))]
use crate::api::ollama::dto::OllamaWebFetchResponse;
use crate::{
    api::ollama::{
        dto::{
            ModelfileMessageDto, OllamaCopyRequest, OllamaCopyResponse, OllamaCreateRequest,
            OllamaCreateResponse, OllamaDeleteRequest, OllamaDeleteResponse, OllamaDuration,
        },
        tags::{check_model_match, ollama_error_response, set_ollama_model_loaded},
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Default `keep_alive` window in seconds (`300s` = 5 minutes).
pub const DEFAULT_OLLAMA_KEEP_ALIVE_SECS: u64 = 300;

/// Normalize an Ollama model or alias name so untagged names receive `:latest`.
#[must_use]
pub fn normalize_ollama_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.contains(':') {
        trimmed.to_owned()
    } else {
        format!("{trimmed}{}", names::TAG_LATEST)
    }
}

/// Compiled representation of an Ollama `Modelfile` registered under an alias (`L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaAliasEntry {
    /// Canonical tagged alias name (e.g. `"custom-coder:latest"`).
    pub name: String,
    /// Raw name as provided during creation or copy.
    pub raw_name: String,
    /// Base `FROM` model identifier or checkpoint path.
    pub from: String,
    /// Compiled `SYSTEM` prompt.
    pub system: Option<String>,
    /// Compiled `TEMPLATE` string.
    pub template: Option<String>,
    /// Compiled `PARAMETER` key-value pairs in declaration order.
    pub parameters: Vec<(String, String)>,
    /// Compiled `ADAPTER` (`LoRA`) path.
    pub adapter: Option<String>,
    /// Compiled `QUANTIZE` target.
    pub quantize: Option<String>,
    /// Compiled `LICENSE` text.
    pub license: Option<String>,
    /// Compiled `MESSAGE` exemplar conversation turns.
    pub messages: Vec<ModelfileMessageDto>,
    /// Canonical rendered `Modelfile` source.
    pub modelfile: String,
    /// Content/manifest digest (`sha256:<hex>`).
    pub digest: String,
    /// Optional underlying GGUF or `SafeTensors` blob path on disk (shared across `/api/copy` tags).
    pub blob_path: Option<PathBuf>,
    /// Optional size in bytes of the underlying blob or base model.
    pub size_bytes: Option<u64>,
    /// Timestamp when the alias was created or copied.
    pub modified_at: SystemTime,
}

#[derive(Debug)]
struct StateOllamaLifecycle {
    aliases: HashMap<String, OllamaAliasEntry>,
    keep_alive_secs: u64,
    indefinite_keep_alive: bool,
    model_loaded: Option<bool>,
    expires_at: Option<SystemTime>,
    expose_web: Option<bool>,
    search_provider: Option<Arc<dyn WebSearchProvider>>,
    #[cfg(any(test, debug_assertions))]
    web_fetch_fixtures: HashMap<String, OllamaWebFetchResponse>,
}

impl Default for StateOllamaLifecycle {
    fn default() -> Self {
        Self {
            aliases: HashMap::new(),
            keep_alive_secs: DEFAULT_OLLAMA_KEEP_ALIVE_SECS,
            indefinite_keep_alive: false,
            model_loaded: None,
            expires_at: None,
            expose_web: None,
            search_provider: None,
            #[cfg(any(test, debug_assertions))]
            web_fetch_fixtures: HashMap::new(),
        }
    }
}

fn ollama_lifecycle_registry() -> &'static RwLock<HashMap<u64, StateOllamaLifecycle>> {
    static REGISTRY: OnceLock<RwLock<HashMap<u64, StateOllamaLifecycle>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn read_lifecycle_registry()
-> std::sync::RwLockReadGuard<'static, HashMap<u64, StateOllamaLifecycle>> {
    match ollama_lifecycle_registry().read() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("ollama_lifecycle_registry read lock poisoned; recovering");
            poisoned.into_inner()
        }
    }
}

fn write_lifecycle_registry()
-> std::sync::RwLockWriteGuard<'static, HashMap<u64, StateOllamaLifecycle>> {
    match ollama_lifecycle_registry().write() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("ollama_lifecycle_registry write lock poisoned; recovering");
            poisoned.into_inner()
        }
    }
}

fn state_key(state: &Arc<AppState>) -> u64 {
    state.state_id()
}

pub(crate) fn remove_ollama_lifecycle_for_state_id(state_id: u64) {
    write_lifecycle_registry().remove(&state_id);
}

/// Mark the primary model as loaded for `state` at the start of an active inference request (`L145.B.2`).
pub fn mark_ollama_model_loaded_for_state(state: &Arc<AppState>) {
    set_ollama_model_loaded(true);
    let key = state_key(state);
    let default_ka =
        state
            .config
            .keep_alive
            .as_ref()
            .map_or(DEFAULT_OLLAMA_KEEP_ALIVE_SECS, |ka| {
                let s = ka.to_keep_alive_secs();
                if s == 0 {
                    DEFAULT_OLLAMA_KEEP_ALIVE_SECS
                } else {
                    s
                }
            });
    let mut guard = write_lifecycle_registry();
    let entry = guard.entry(key).or_default();
    entry.model_loaded = Some(true);
    if entry.keep_alive_secs == 0 {
        entry.keep_alive_secs = default_ka;
    }
    drop(guard);
}

/// Update the active `keep_alive` window (in seconds) for `state` (`L137.F.2`, `L145.B.2`).
pub fn set_ollama_keep_alive_secs_for_state(state: &Arc<AppState>, keep_alive_secs: u64) {
    let key = state_key(state);
    let mut guard = write_lifecycle_registry();
    let entry = guard.entry(key).or_default();
    entry.keep_alive_secs = keep_alive_secs;
    if keep_alive_secs == 0 {
        entry.model_loaded = Some(false);
        entry.indefinite_keep_alive = false;
        entry.expires_at = None;
    } else {
        entry.model_loaded = Some(true);
        entry.expires_at =
            SystemTime::now().checked_add(std::time::Duration::from_secs(keep_alive_secs));
    }
    drop(guard);
}

/// Apply an optional [`OllamaDuration`] `keep_alive` parameter to `state` (`L137.F.2`, `L145.B.2`).
///
/// Falls back to `[serve] keep_alive` in [`AppState::config`], updating model residency and `expires_at`:
/// - `keep_alive = 0` (or `"0"`, `"0s"`): unloads the model immediately after the response completes.
/// - Negative value (`< 0`, e.g. `-1`, `"-1m"`): keeps the model loaded indefinitely.
/// - Positive duration (`"5m"`, `"300s"`, `300`): schedules the model expiration deadline.
pub fn apply_ollama_keep_alive_for_state(
    state: &Arc<AppState>,
    keep_alive: Option<&OllamaDuration>,
) {
    let effective = keep_alive.or(state.config.keep_alive.as_ref());
    let Some(ka) = effective else {
        set_ollama_model_loaded(true);
        let key = state_key(state);
        let mut guard = write_lifecycle_registry();
        let entry = guard.entry(key).or_default();
        entry.model_loaded = Some(true);
        if entry.keep_alive_secs == 0 {
            entry.keep_alive_secs = DEFAULT_OLLAMA_KEEP_ALIVE_SECS;
        }
        let secs = entry.keep_alive_secs;
        entry.expires_at = SystemTime::now().checked_add(std::time::Duration::from_secs(secs));
        drop(guard);
        return;
    };

    if ka.is_zero() {
        set_ollama_model_loaded(false);
        set_ollama_keep_alive_secs_for_state(state, 0);
        if crate::api::llamacpp::evict_router_model_for_state(
            state,
            state.backend.model_name(),
            None,
        ) {
            tracing::debug!(
                model = state.backend.model_name(),
                "Evicted router model on keep_alive=0"
            );
        }
    } else {
        let secs = ka.to_keep_alive_secs();
        let indefinite = ka.is_negative();
        set_ollama_model_loaded(true);
        let key = state_key(state);
        let mut guard = write_lifecycle_registry();
        let entry = guard.entry(key).or_default();
        entry.model_loaded = Some(true);
        entry.indefinite_keep_alive = indefinite;
        entry.keep_alive_secs = secs;
        entry.expires_at = SystemTime::now().checked_add(std::time::Duration::from_secs(secs));
        drop(guard);
    }
}

/// Returns `true` if the primary model is currently loaded for `state` (`L145.B.2`).
#[must_use]
pub fn is_ollama_model_loaded_for_state(state: &Arc<AppState>) -> bool {
    if !crate::api::ollama::tags::is_ollama_model_loaded() {
        return false;
    }
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    if let Some(entry) = guard.get(&key) {
        if entry.model_loaded == Some(false) {
            return false;
        }
        if !entry.indefinite_keep_alive
            && let Some(exp) = entry.expires_at
            && SystemTime::now() >= exp
        {
            return false;
        }
    }
    drop(guard);
    true
}

/// Returns `true` if `state` currently has an indefinite (`< 0`) `keep_alive` policy (`L145.B.2`).
#[must_use]
pub fn is_ollama_indefinite_keep_alive_for_state(state: &Arc<AppState>) -> bool {
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    if let Some(entry) = guard.get(&key) {
        return entry.indefinite_keep_alive;
    }
    drop(guard);
    state
        .config
        .keep_alive
        .as_ref()
        .is_some_and(OllamaDuration::is_negative)
}

/// Query the active `keep_alive` window in seconds for `state` (`L137.F.2`, `L145.B.2`).
#[must_use]
pub fn ollama_keep_alive_secs_for_state(state: &Arc<AppState>) -> u64 {
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    if let Some(st) = guard.get(&key)
        && st.keep_alive_secs > 0
    {
        return st.keep_alive_secs;
    }
    drop(guard);
    if let Some(ref ka) = state.config.keep_alive {
        let secs = ka.to_keep_alive_secs();
        if secs > 0 {
            return secs;
        }
    }
    DEFAULT_OLLAMA_KEEP_ALIVE_SECS
}

/// Query the scheduled expiration timestamp for the primary model in `state` (`L145.B.2`).
#[must_use]
pub fn ollama_expires_at_for_state(state: &Arc<AppState>) -> SystemTime {
    let indefinite = is_ollama_indefinite_keep_alive_for_state(state);
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    if let Some(st) = guard.get(&key)
        && let Some(exp) = st.expires_at
        && (indefinite || exp > SystemTime::now())
    {
        return exp;
    }
    drop(guard);
    let secs = if indefinite {
        86_400 * 365
    } else {
        ollama_keep_alive_secs_for_state(state)
    };
    SystemTime::now()
        .checked_add(std::time::Duration::from_secs(secs))
        .unwrap_or_else(SystemTime::now)
}

/// Configure whether policy-gated `/api/experimental/web_search` and `/api/experimental/web_fetch`
/// are enabled (`[server.tools] expose_web = true` in `agent.toml`) for `state` (`L137.F.2`, `L179.B`).
pub fn set_expose_web_for_state(state: &Arc<AppState>, expose_web: bool) {
    let key = state_key(state);
    write_lifecycle_registry()
        .entry(key)
        .or_default()
        .expose_web = Some(expose_web);
}

/// Return whether `/api/experimental/web_search` and `/api/experimental/web_fetch` are enabled.
///
/// Defaults to `false`; checks per-state override, `[server.tools] expose_web`, and
/// `FLM_SERVE_EXPOSE_WEB` (`L137.F.2`, `L179.B`).
#[must_use]
pub fn is_expose_web_enabled_for_state(state: &Arc<AppState>) -> bool {
    let key = state_key(state);
    let override_opt = read_lifecycle_registry()
        .get(&key)
        .and_then(|entry| entry.expose_web);
    if let Some(explicit) = override_opt {
        return explicit;
    }
    if state.config.tools.expose_web {
        return true;
    }
    std::env::var_os(web_tools::ENV_FLM_SERVE_EXPOSE_WEB).is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
    })
}

/// Register a custom [`WebSearchProvider`] for `state` (used by `/api/experimental/web_search`, `L137.F.2`).
pub fn set_web_search_provider_for_state(
    state: &Arc<AppState>,
    provider: Arc<dyn WebSearchProvider>,
) {
    let key = state_key(state);
    write_lifecycle_registry()
        .entry(key)
        .or_default()
        .search_provider = Some(provider);
}

/// Register a deterministic offline web fetch fixture for tests only (`L137.F.2`, `L179.B`).
///
/// Absent from release builds (`#[cfg(any(test, debug_assertions))]`) and refuses any URL whose
/// scheme or hostname violates strict SSRF policy.
#[cfg(any(test, debug_assertions))]
#[doc(hidden)]
pub fn set_web_fetch_fixture_for_state(
    state: &Arc<AppState>,
    url: &str,
    fixture: OllamaWebFetchResponse,
) {
    let trimmed = url.trim();
    if let Err(reason) = web_tools::validate_url_syntax_and_hostname_ssrf(trimmed) {
        tracing::warn!(url = trimmed, reason = %reason, "Refusing to register SSRF-blocked web_fetch test fixture");
        return;
    }
    let key = state_key(state);
    write_lifecycle_registry()
        .entry(key)
        .or_default()
        .web_fetch_fixtures
        .insert(trimmed.to_owned(), fixture);
}

/// List all registered Ollama model aliases for `state` (`L137.F.2`).
#[must_use]
pub fn list_ollama_aliases_for_state(state: &Arc<AppState>) -> Vec<OllamaAliasEntry> {
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    let Some(st) = guard.get(&key) else {
        return Vec::new();
    };
    let mut list: Vec<OllamaAliasEntry> = st.aliases.values().cloned().collect();
    drop(guard);
    list.sort_by(|a, b| a.name.cmp(&b.name));
    list
}

/// Find a registered Ollama model alias by name (matching both `alias` and `alias:latest`, `L137.F.2`).
#[must_use]
pub fn find_ollama_alias_for_state(state: &Arc<AppState>, name: &str) -> Option<OllamaAliasEntry> {
    let norm = normalize_ollama_tag(name);
    if norm.is_empty() {
        return None;
    }
    let key = state_key(state);
    read_lifecycle_registry()
        .get(&key)?
        .aliases
        .get(&norm)
        .cloned()
}

/// Return the number of registered aliases in `state` that currently reference `blob_path` (`L137.F.2`).
#[must_use]
pub fn blob_ref_count_for_state(state: &Arc<AppState>, blob_path: &Path) -> usize {
    let key = state_key(state);
    let guard = read_lifecycle_registry();
    let count = guard.get(&key).map_or(0, |st| {
        st.aliases
            .values()
            .filter(|entry| entry.blob_path.as_deref() == Some(blob_path))
            .count()
    });
    drop(guard);
    count
}

/// Returns the server's managed Ollama model blobs directory (`<temp_dir>/flm_ollama_blobs`).
#[must_use]
pub fn ollama_blobs_dir() -> PathBuf {
    std::env::temp_dir().join("flm_ollama_blobs")
}

fn has_parent_dir_traversal(path: &Path) -> bool {
    path.to_string_lossy().contains("..")
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
}

fn has_model_blob_extension(path: &Path) -> bool {
    path.extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("gguf")
            || ext.eq_ignore_ascii_case("safetensors")
            || ext.eq_ignore_ascii_case("bin")
    })
}

fn validate_ollama_alias_name(raw: &str) -> Result<(), ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(ApiError::bad_request(
            "Ollama model/alias name must be 1..=128 characters",
        ));
    }
    if trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
        || trimmed.starts_with('.')
    {
        return Err(ApiError::bad_request(
            "Invalid Ollama model/alias name: path traversal and leading slashes/dots are forbidden",
        ));
    }
    Ok(())
}

/// Returns `true` when `path` is a safe model blob path strictly inside [`ollama_blobs_dir`].
///
/// Rejects empty paths, relative paths, `..` traversal components, symlinks, non-weight extensions,
/// and any path outside [`ollama_blobs_dir`] (`SEC-17`).
#[must_use]
pub fn is_managed_ollama_blob_path(path: &Path) -> bool {
    if path.as_os_str().is_empty()
        || !path.is_absolute()
        || has_parent_dir_traversal(path)
        || !has_model_blob_extension(path)
    {
        return false;
    }
    let blobs_dir = ollama_blobs_dir();
    if !path.starts_with(&blobs_dir) {
        return false;
    }
    match path.strip_prefix(&blobs_dir) {
        Ok(rel) => {
            let mut cur = blobs_dir.clone();
            for comp in rel.components() {
                cur.push(comp.as_os_str());
                match fs::symlink_metadata(&cur) {
                    Ok(sym_meta) if sym_meta.file_type().is_symlink() => return false,
                    Ok(_) => {}
                    Err(err) => {
                        tracing::trace!(path = %cur.display(), error = %err, "Component not present yet during blob symlink walk");
                    }
                }
            }
        }
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "Blob path outside blobs_dir");
            return false;
        }
    }
    match fs::canonicalize(path) {
        Ok(canon_path) => {
            let canon_blobs = match fs::canonicalize(&blobs_dir) {
                Ok(p) => p,
                Err(err) => {
                    tracing::trace!(error = %err, "Managed blobs dir not created yet");
                    return false;
                }
            };
            canon_path.starts_with(&canon_blobs)
        }
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "Blob path not canonicalizable yet");
            true
        }
    }
}

fn resolve_validated_modelfile_blob_path(
    req: &OllamaCreateRequest,
    from_spec: &str,
    inherited_alias: Option<&OllamaAliasEntry>,
) -> Result<Option<PathBuf>, ApiError> {
    let explicit_blob = match req
        .blob_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw_bp) => {
            let bp = PathBuf::from(raw_bp);
            if has_parent_dir_traversal(&bp) || !is_managed_ollama_blob_path(&bp) {
                return Err(ApiError::bad_request(
                    "Invalid blob_path: path traversal ('..') and paths outside the managed Ollama blobs directory are forbidden",
                ));
            }
            Some(bp)
        }
        None => None,
    };
    let candidate_from_path = Path::new(from_spec);
    if has_parent_dir_traversal(candidate_from_path) {
        return Err(ApiError::bad_request(
            "Invalid Modelfile FROM directive: path traversal ('..') is forbidden",
        ));
    }
    if (candidate_from_path.is_absolute() || from_spec.starts_with('~'))
        && !is_managed_ollama_blob_path(candidate_from_path)
    {
        return Err(ApiError::bad_request(
            "Invalid Modelfile FROM path: host paths outside the managed Ollama blobs directory are forbidden",
        ));
    }
    let has_model_ext = has_model_blob_extension(candidate_from_path);
    if let Some(bp) = explicit_blob {
        Ok(Some(bp))
    } else if let Some(parent_alias) = inherited_alias
        && parent_alias.blob_path.is_some()
    {
        Ok(parent_alias.blob_path.clone())
    } else if is_managed_ollama_blob_path(candidate_from_path)
        && (has_model_ext || candidate_from_path.is_file())
    {
        Ok(Some(candidate_from_path.to_path_buf()))
    } else {
        Ok(None)
    }
}

fn unquote_modelfile_value(raw: &str) -> String {
    let s = raw.trim();
    if let Some(inner) = s
        .strip_prefix("\"\"\"")
        .and_then(|r| r.strip_suffix("\"\"\""))
    {
        return inner.trim().to_owned();
    }
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        return s[1..s.len() - 1].to_owned();
    }
    s.to_owned()
}

/// Compile an [`OllamaCreateRequest`] (either raw `Modelfile` text or structured fields) into an
/// [`OllamaAliasEntry`] using [`flm_safetensors::ModelfileSpec`] (`L137.F.2`).
///
/// Supports `FROM`, `SYSTEM`, `TEMPLATE`, `PARAMETER`, `ADAPTER`, `QUANTIZE`, `LICENSE`, and `MESSAGE`.
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if the alias name is missing, `FROM` is missing, or the
/// `Modelfile` contains invalid syntax or unknown directives.
pub fn compile_ollama_modelfile(
    state: &Arc<AppState>,
    req: &OllamaCreateRequest,
) -> Result<OllamaAliasEntry, ApiError> {
    let raw_name = req
        .name
        .as_deref()
        .or(req.model.as_deref())
        .unwrap_or("")
        .trim();
    if raw_name.is_empty() {
        return Err(ApiError::bad_request(
            "Field 'name' or 'model' is required for POST /api/create",
        ));
    }
    validate_ollama_alias_name(raw_name)?;
    let canonical_name = normalize_ollama_tag(raw_name);

    let mut extracted_license: Option<String> = None;
    let mut extracted_messages: Vec<ModelfileMessageDto> = Vec::new();
    let mut core_lines: Vec<String> = Vec::new();

    if let Some(ref mf_raw) = req.modelfile {
        for raw_line in mf_raw.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.splitn(2, char::is_whitespace);
            let directive = parts.next().unwrap_or("").to_ascii_uppercase();
            let rest = parts.next().unwrap_or("").trim();
            match directive.as_str() {
                "LICENSE" => {
                    if rest.is_empty() {
                        return Err(ApiError::bad_request(
                            "Modelfile LICENSE directive requires non-empty text",
                        ));
                    }
                    extracted_license = Some(unquote_modelfile_value(rest));
                }
                "MESSAGE" => {
                    let mut msg_parts = rest.splitn(2, char::is_whitespace);
                    let role = msg_parts.next().unwrap_or("").trim().to_ascii_lowercase();
                    let content = msg_parts.next().unwrap_or("").trim();
                    if !matches!(role.as_str(), "system" | "user" | "assistant")
                        || content.is_empty()
                    {
                        return Err(ApiError::bad_request(
                            "Modelfile MESSAGE directive requires '<role> <content>' where role is system, user, or assistant",
                        ));
                    }
                    extracted_messages.push(ModelfileMessageDto {
                        role,
                        content: unquote_modelfile_value(content),
                    });
                }
                _ => {
                    core_lines.push(line.to_owned());
                }
            }
        }
    }

    if core_lines.is_empty() {
        let from_fallback = req
            .from
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| state.backend.model_name());
        core_lines.push(format!("FROM {from_fallback}"));
    } else if !core_lines.iter().any(|l| {
        l.split_whitespace()
            .next()
            .is_some_and(|d| d.eq_ignore_ascii_case("FROM"))
    }) && let Some(from_field) =
        req.from.as_deref().map(str::trim).filter(|s| !s.is_empty())
    {
        core_lines.insert(0, format!("FROM {from_field}"));
    }

    let core_modelfile_str = core_lines.join("\n");
    let mut spec = ModelfileSpec::parse(&core_modelfile_str)
        .map_err(|e| ApiError::bad_request(format!("Invalid Modelfile: {e}")))?;

    if let Some(ref sys) = req.system {
        spec.system = Some(sys.clone());
    }
    if let Some(ref tpl) = req.template {
        spec.template = Some(tpl.clone());
    }
    if let Some(ref adp) = req.adapter {
        spec.adapter = Some(adp.clone());
    }
    if let Some(ref q) = req.quantize {
        spec.quantize = Some(q.clone());
    }
    if let Some(ref lic) = req.license {
        extracted_license = Some(lic.clone());
    }
    if let Some(ref msgs) = req.messages {
        extracted_messages.extend(msgs.iter().cloned());
    }
    if let Some(ref param_map) = req.parameters {
        let mut sorted_keys: Vec<&String> = param_map.keys().collect();
        sorted_keys.sort();
        for k in sorted_keys {
            if let Some(v) = param_map.get(k) {
                let val_str = match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                spec.parameters.insert(k.clone(), val_str);
            }
        }
    }

    let inherited_alias = find_ollama_alias_for_state(state, &spec.from);
    let resolved_blob_path =
        resolve_validated_modelfile_blob_path(req, &spec.from, inherited_alias.as_ref())?;

    let size_bytes = resolved_blob_path
        .as_deref()
        .and_then(|p| match fs::metadata(p) {
            Ok(meta) => Some(meta.len()),
            Err(err) => {
                tracing::trace!(path = %p.display(), error = %err, "Blob path metadata unavailable during Modelfile compilation");
                None
            }
        })
        .or_else(|| inherited_alias.as_ref().and_then(|a| a.size_bytes))
        .or_else(|| state.backend.model_descriptor().size_bytes);

    // Render canonical Modelfile text.
    let mut rendered_lines = vec![format!("FROM {}", spec.from)];
    if let Some(ref sys) = spec.system {
        rendered_lines.push(format!("SYSTEM \"{sys}\""));
    }
    if let Some(ref tpl) = spec.template {
        rendered_lines.push(format!("TEMPLATE \"{tpl}\""));
    }
    if let Some(ref adp) = spec.adapter {
        rendered_lines.push(format!("ADAPTER {adp}"));
    }
    if let Some(ref q) = spec.quantize {
        rendered_lines.push(format!("QUANTIZE {q}"));
    }
    for (k, v) in &spec.parameters {
        rendered_lines.push(format!("PARAMETER {k} {v}"));
    }
    if let Some(ref lic) = extracted_license {
        rendered_lines.push(format!("LICENSE \"{lic}\""));
    }
    for msg in &extracted_messages {
        rendered_lines.push(format!("MESSAGE {} {}", msg.role, msg.content));
    }
    let (mut hasher, rendered_modelfile) = (Sha256::new(), rendered_lines.join("\n"));
    match resolved_blob_path.as_deref() {
        Some(blob_path) => match stream_sha256_update_from_file(blob_path, &mut hasher) {
            Ok(()) => {}
            Err(err) => {
                tracing::trace!(error = %err, "Blob stream read unavailable during Modelfile digest; hashing Modelfile spec");
                hasher.update(rendered_modelfile.as_bytes());
            }
        },
        None => hasher.update(rendered_modelfile.as_bytes()),
    }
    let digest = format!("sha256:{}", hex::encode(hasher.finalize()));

    Ok(OllamaAliasEntry {
        name: canonical_name,
        raw_name: raw_name.to_owned(),
        from: spec.from,
        system: spec.system,
        template: spec.template,
        parameters: spec.parameters.into_iter().collect(),
        adapter: spec.adapter,
        quantize: spec.quantize,
        license: extracted_license,
        messages: extracted_messages,
        modelfile: rendered_modelfile,
        digest,
        blob_path: resolved_blob_path,
        size_bytes,
        modified_at: SystemTime::now(),
    })
}

const STREAM_HASH_BUF_BYTES: usize = 65_536;

fn stream_sha256_update_from_file(path: &Path, hasher: &mut Sha256) -> std::io::Result<()> {
    use std::io::Read as _;
    let sym = fs::symlink_metadata(path)?;
    if sym.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to hash symlink blob",
        ));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(path)?;
    let mut buf = vec![0u8; STREAM_HASH_BUF_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = buf.get(..n) {
            hasher.update(chunk);
        }
    }
    Ok(())
}

/// Handle `POST /api/create` compiling a `ModelfileSpec` (`FROM`, `SYSTEM`, `TEMPLATE`,
/// `PARAMETER`, `ADAPTER`, `LICENSE`, `MESSAGE`) into a registered model alias (`L137.F.2`).
pub async fn handle_create(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<OllamaCreateRequest>,
) -> Response {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return ollama_error_response(&ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids POST /api/create",
        ));
    }
    let state_for_compile = Arc::clone(&state);
    let compile_res =
        tokio::task::spawn_blocking(move || compile_ollama_modelfile(&state_for_compile, &req))
            .await;
    let entry = match compile_res {
        Ok(Ok(compiled)) => compiled,
        Ok(Err(err)) => return ollama_error_response(&err),
        Err(join_err) => {
            return ollama_error_response(&ApiError::internal(
                format!("POST /api/create compile worker failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            ));
        }
    };
    let params_map: HashMap<String, String> = entry.parameters.iter().cloned().collect();
    let resp = OllamaCreateResponse {
        status: "success".to_owned(),
        model: entry.raw_name.clone(),
        from: entry.from.clone(),
        system: entry.system.clone(),
        template: entry.template.clone(),
        parameters: params_map,
        adapter: entry.adapter.clone(),
        quantize: entry.quantize.clone(),
        license: entry.license.clone(),
        messages: entry.messages.clone(),
        digest: entry.digest.clone(),
    };
    write_lifecycle_registry()
        .entry(state_key(&state))
        .or_default()
        .aliases
        .insert(entry.name.clone(), entry);
    Json(resp).into_response()
}

/// Handle `POST /api/copy` (`{ source, destination }` alias registration sharing the underlying
/// model blob reference, `L137.F.2`).
pub async fn handle_copy(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<OllamaCopyRequest>,
) -> Response {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return ollama_error_response(&ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids POST /api/copy",
        ));
    }
    let src_raw = req.source.trim();
    let dst_raw = req.destination.trim();
    if src_raw.is_empty() || dst_raw.is_empty() {
        return ollama_error_response(&ApiError::bad_request(
            "Both 'source' and 'destination' are required for POST /api/copy",
        ));
    }
    if let Err(err) =
        validate_ollama_alias_name(src_raw).and_then(|()| validate_ollama_alias_name(dst_raw))
    {
        return ollama_error_response(&err);
    }

    let src_norm = normalize_ollama_tag(src_raw);
    let dst_norm = normalize_ollama_tag(dst_raw);
    let current_backend_model = state.backend.model_name();

    let source_entry = if let Some(existing) = find_ollama_alias_for_state(&state, &src_norm) {
        existing
    } else if check_model_match(Some(src_raw), current_backend_model) {
        let desc = state.backend.model_descriptor();
        let mut hasher = Sha256::new();
        hasher.update(current_backend_model.as_bytes());
        let fallback_hex = hex::encode(hasher.finalize());
        let fallback_digest = format!("sha256:{fallback_hex}");
        let digest = desc
            .digest
            .as_ref()
            .map_or(fallback_digest, crate::backend::ModelDigest::to_wire_string);
        OllamaAliasEntry {
            name: src_norm.clone(),
            raw_name: src_raw.to_owned(),
            from: current_backend_model.to_owned(),
            system: Some(names::DEFAULT_SYSTEM_PROMPT.to_owned()),
            template: None,
            parameters: Vec::new(),
            adapter: None,
            quantize: desc.quantization,
            license: desc.license,
            messages: Vec::new(),
            modelfile: format!("FROM {current_backend_model}\n"),
            digest,
            blob_path: None,
            size_bytes: desc.size_bytes,
            modified_at: SystemTime::now(),
        }
    } else {
        return ollama_error_response(&ApiError::not_found(format!(
            "{}: '{src_raw}'",
            names::MSG_MODEL_NOT_FOUND
        )));
    };

    let mut copied = source_entry.clone();
    copied.name.clone_from(&dst_norm);
    dst_raw.clone_into(&mut copied.raw_name);
    copied.modified_at = SystemTime::now();
    let digest = copied.digest.clone();
    let blob_path_opt = copied.blob_path.clone();

    let key = state_key(&state);
    let shared_blob_refs = {
        let mut guard = write_lifecycle_registry();
        let st = guard.entry(key).or_default();
        st.aliases
            .entry(src_norm.clone())
            .or_insert_with(|| source_entry);
        st.aliases.insert(dst_norm.clone(), copied);
        let count = st
            .aliases
            .values()
            .filter(|a| {
                if let Some(ref bp) = blob_path_opt {
                    a.blob_path.as_ref() == Some(bp)
                } else {
                    a.digest == digest
                }
            })
            .count();
        drop(guard);
        count
    };

    Json(OllamaCopyResponse {
        status: "success".to_owned(),
        source: src_norm,
        destination: dst_norm,
        digest,
        shared_blob_refs,
    })
    .into_response()
}

/// Handle `DELETE /api/delete` removing `{ name }` alias with shared-blob reference protection.
///
/// Underlying GGUF/`SafeTensors` files still referenced by another tag are never unlinked (`L137.F.2`).
pub async fn handle_delete(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<OllamaDeleteRequest>,
) -> Response {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return ollama_error_response(&ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids DELETE /api/delete",
        ));
    }
    let raw_name = req.name.trim();
    if raw_name.is_empty() {
        return ollama_error_response(&ApiError::bad_request(
            "Field 'name' (or 'model') is required for DELETE /api/delete",
        ));
    }
    if let Err(err) = validate_ollama_alias_name(raw_name) {
        return ollama_error_response(&err);
    }
    let norm_name = normalize_ollama_tag(raw_name);
    let key = state_key(&state);

    let (removed_entry, remaining_blob_refs) = {
        let mut guard = write_lifecycle_registry();
        let Some(st) = guard.get_mut(&key) else {
            return ollama_error_response(&ApiError::not_found(format!(
                "{}: '{raw_name}'",
                names::MSG_MODEL_NOT_FOUND
            )));
        };
        let Some(removed) = st.aliases.remove(&norm_name) else {
            return ollama_error_response(&ApiError::not_found(format!(
                "{}: '{raw_name}'",
                names::MSG_MODEL_NOT_FOUND
            )));
        };
        let refs = st
            .aliases
            .values()
            .filter(|a| {
                if let Some(ref bp) = removed.blob_path {
                    a.blob_path.as_ref() == Some(bp)
                } else {
                    a.digest == removed.digest
                }
            })
            .count();
        drop(guard);
        (removed, refs)
    };

    // Shared-blob reference & managed-directory guard: ONLY unlink the underlying blob file if
    // NO remaining alias/tag references it (`remaining_blob_refs == 0`) AND the path resides
    // inside the server's managed Ollama blobs directory.
    let mut blob_unlinked = false;
    if remaining_blob_refs == 0
        && let Some(ref blob_path) = removed_entry.blob_path
        && is_managed_ollama_blob_path(blob_path)
        && blob_path.is_file()
    {
        match fs::remove_file(blob_path) {
            Ok(()) => {
                blob_unlinked = true;
            }
            Err(err) => {
                tracing::warn!(
                    path = %blob_path.display(),
                    error = %err,
                    "Failed unlinking unreferenced Ollama model blob on DELETE /api/delete"
                );
            }
        }
    }

    Json(OllamaDeleteResponse {
        status: "deleted".to_owned(),
        name: norm_name,
        deleted: true,
        blob_unlinked,
        remaining_blob_refs,
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_managed_ollama_blob_path_rejects_traversal_and_host_files() {
        for bad in [
            "/etc/passwd",
            "/tmp/../etc/passwd",
            "../weights/model.gguf",
            "/tmp/not_a_blob.txt",
        ] {
            assert!(
                !is_managed_ollama_blob_path(Path::new(bad)),
                "must reject {bad}"
            );
        }
        assert!(is_managed_ollama_blob_path(
            &ollama_blobs_dir().join("sha256-deadbeef.gguf")
        ));
    }
}
