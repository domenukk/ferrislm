//! Dynamic `LoRA` adapter hot-swapping and runtime scale control endpoints (`L76.C.3`, `L137.F.1`).
//!
//! Exposes:
//! - `/v1/lora/load`, `/v1/lora/unload`, and `/v1/lora/list` for dynamic adapter registration
//! - `GET /lora-adapters` and `POST /lora-adapters` (`docs/design/llama_cpp_parity.md` §6.1) for
//!   `llama-server` compatible per-adapter runtime `scale: f32` inspection and adjustment (`[{"id": 0, "scale": 0.75}]`)

#![forbid(unsafe_code)]

use std::{
    path::{Component, Path, PathBuf, Prefix},
    sync::Arc,
};

use axum::{Extension, Json, extract::State};
pub use flm_runtime::lora::{
    AdapterHotSwapManager, AdapterInfo, LoraActivation, RequestLoraAdapter, RequestLoraId,
    can_coalesce_adapter_sets, partition_into_isolated_adapter_batches,
};
use serde::{Deserialize, Serialize};

use crate::{auth_keys::AuthenticatedClient, error::ApiError, state::AppState};

/// Default runtime scale factor applied when a `LoRA` adapter is first loaded.
pub const DEFAULT_LORA_SCALE: f32 = 1.0;

/// Request payload to register and load a `LoRA` adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadLoraRequest {
    /// Unique identifier for the adapter.
    #[serde(alias = "adapter_name")]
    pub name: String,
    /// Path to the adapter weights artifact on disk.
    #[serde(alias = "adapter_path")]
    pub path: PathBuf,
    /// Targeted model layer indices.
    #[serde(default)]
    pub target_layers: Vec<usize>,
    /// Optional aLoRA invocation token sequence (`L145.D.2`). When omitted, activation metadata is
    /// discovered from the adapter artifact (`safetensors` `__metadata__` or `adapter_config.json`).
    #[serde(default, alias = "alora_invocation_tokens")]
    pub invocation_tokens: Option<Vec<u32>>,
    /// Optional initial runtime scale multiplier. Defaults to [`DEFAULT_LORA_SCALE`] (`1.0`) if omitted.
    #[serde(default)]
    pub scale: Option<f32>,
}

/// Response payload from an adapter load operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadLoraResponse {
    /// Whether the load succeeded.
    pub success: bool,
    /// Metadata for the loaded adapter.
    pub adapter: AdapterInfo,
}

/// Request payload to unload an active `LoRA` adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadLoraRequest {
    /// Unique identifier of the adapter to unload.
    pub name: String,
}

/// Response payload from an adapter unload operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnloadLoraResponse {
    /// Whether the unload succeeded.
    pub success: bool,
    /// Identifier of the unloaded adapter.
    pub name: String,
}

/// Response payload listing all currently active `LoRA` adapters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListLoraResponse {
    /// Currently loaded adapters.
    pub adapters: Vec<AdapterInfo>,
    /// Total number of loaded adapters.
    pub total: usize,
}

/// `llama.cpp`-compatible `LoRA` adapter descriptor returned by `GET /lora-adapters` and `POST /lora-adapters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraAdapterScaleEntry {
    /// Zero-based deterministic adapter slot index.
    pub id: usize,
    /// Unique adapter name.
    pub name: String,
    /// Filesystem path to the adapter weights file.
    pub path: String,
    /// Active runtime scale multiplier (`0.0` disables the adapter without unloading weights).
    pub scale: f32,
    /// Optional aLoRA invocation token sequence when the adapter uses [`LoraActivation::AfterInvocation`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation_tokens: Option<Vec<u32>>,
}

/// Individual scale update item in `POST /lora-adapters` (`[{"id": 0, "scale": 0.75}]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraAdapterScalePatch {
    /// Target zero-based adapter index (as returned by `GET /lora-adapters`).
    #[serde(default)]
    pub id: Option<usize>,
    /// Optional target adapter name alternative to `id`.
    #[serde(default)]
    pub name: Option<String>,
    /// New runtime scale factor to apply.
    pub scale: f32,
}

const ACTION_LOAD: &str = "load";
const ACTION_UNLOAD: &str = "unload";
const ACTION_SCALE: &str = "scale";
const SAFETENSORS_EXT: &str = "safetensors";
const ADAPTER_MODEL_FILENAME: &str = "adapter_model.safetensors";
const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
const MAX_ADAPTER_NAME_LEN: usize = 128;

fn is_forbidden_host_lora_prefix(path: &Path) -> bool {
    const FORBIDDEN_ROOTS: &[&str] = &[
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/root",
        "/boot",
        "/var/log",
        "/private/etc",
    ];
    if FORBIDDEN_ROOTS.iter().any(|root| path.starts_with(root)) {
        return true;
    }
    for comp in path.components() {
        if let Component::Normal(seg) = comp {
            let lower = seg.to_string_lossy().to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                ".ssh"
                    | ".gnupg"
                    | ".aws"
                    | ".git"
                    | ".jj"
                    | ".flm"
                    | "agent.local.toml"
                    | "secrets.toml"
            ) || lower == ".env"
                || lower.starts_with(".env.")
            {
                return true;
            }
        }
    }
    false
}

fn validate_adapter_name(name: &str) -> Result<(), ApiError> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_ADAPTER_NAME_LEN {
        return Err(ApiError::bad_request(
            "LoRA adapter name must be 1..=128 characters",
        ));
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(ApiError::bad_request(
            "LoRA adapter name must not contain path separators, '..', or NUL bytes",
        ));
    }
    Ok(())
}

const ENV_FLM_LORA_DIR: &str = "FLM_LORA_DIR";
const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";
const PERCENT_ENCODED_DOT_LOWER: &str = "%2e";
const UNC_BACKSLASH_PREFIX: &str = r"\\";
const UNC_SLASH_PREFIX: &str = "//";
const MSG_LORA_PATH_REJECTED: &str =
    "LoRA adapter path is outside configured allowed directories or invalid";

fn collect_allowed_lora_roots(state: &AppState) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(ref d) = state.lora_dir {
        candidates.push(d.clone());
    }
    if let Some(ref d) = state.models_dir {
        candidates.push(d.clone());
    }
    if let Some(ws) = crate::api::flm::effective_workspace_root(state) {
        candidates.push(ws);
    }
    if let crate::state::TrajectoryStoreAttachment::Attached(ref app) = state.trajectory_store
        && let Some(ref m_dir) = app.inner().config.models_dir
    {
        candidates.push(m_dir.clone());
    }
    for env_key in [ENV_FLM_LORA_DIR, ENV_FLM_MODELS_DIR] {
        if let Some(os_val) = std::env::var_os(env_key) {
            let pb = PathBuf::from(os_val);
            if !pb.as_os_str().is_empty() {
                candidates.push(pb);
            }
        }
    }
    let mut canonical_roots = Vec::new();
    for root in candidates {
        if is_forbidden_host_lora_prefix(&root) {
            continue;
        }
        let Ok(sym) = std::fs::symlink_metadata(&root) else {
            continue;
        };
        if sym.file_type().is_symlink() || !sym.is_dir() {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(&root) else {
            continue;
        };
        if !is_forbidden_host_lora_prefix(&canon) && !canonical_roots.contains(&canon) {
            canonical_roots.push(canon);
        }
    }
    canonical_roots
}

fn verify_no_symlinks_under_root(canon_root: &Path, candidate: &Path) -> bool {
    let Ok(rel) = candidate.strip_prefix(canon_root) else {
        return false;
    };
    let mut cur = canon_root.to_path_buf();
    for comp in rel.components() {
        let Component::Normal(seg) = comp else {
            return false;
        };
        cur.push(seg);
        let Ok(meta) = std::fs::symlink_metadata(&cur) else {
            return false;
        };
        if meta.file_type().is_symlink() {
            return false;
        }
    }
    true
}

fn is_disallowed_raw_lora_path(raw_path: &Path, raw_str: &str, raw_lower: &str) -> bool {
    if raw_str.trim().is_empty()
        || raw_str.contains('\0')
        || raw_lower.contains(PERCENT_ENCODED_DOT_LOWER)
        || raw_str.starts_with('~')
    {
        return true;
    }
    if !cfg!(windows) && raw_str.contains('\\') {
        return true;
    }
    if cfg!(windows)
        && (raw_str.starts_with(UNC_BACKSLASH_PREFIX) || raw_str.starts_with(UNC_SLASH_PREFIX))
    {
        return true;
    }
    for comp in raw_path.components() {
        match comp {
            Component::ParentDir => return true,
            Component::Prefix(prefix_comp) => {
                let allowed_windows_disk = cfg!(windows)
                    && matches!(prefix_comp.kind(), Prefix::Disk(_))
                    && raw_path.is_absolute();
                if !allowed_windows_disk {
                    return true;
                }
            }
            Component::RootDir | Component::CurDir | Component::Normal(_) => {}
        }
    }
    false
}

fn validate_safe_lora_adapter_path(state: &AppState, raw_path: &Path) -> Result<PathBuf, ApiError> {
    let raw_str = raw_path.to_string_lossy();
    let raw_lower = raw_str.to_ascii_lowercase();
    if is_disallowed_raw_lora_path(raw_path, &raw_str, &raw_lower) {
        return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
    }
    if is_forbidden_host_lora_prefix(raw_path) {
        return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
    }
    let allowed_roots = collect_allowed_lora_roots(state);
    if allowed_roots.is_empty() {
        return Err(ApiError::forbidden(
            "LoRA adapter loading requires a configured lora_dir, models_dir, or workspace_root",
        ));
    }

    let resolved_candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        allowed_roots
            .iter()
            .map(|root| root.join(raw_path))
            .find(|joined| match std::fs::symlink_metadata(joined) {
                Ok(_meta) => true,
                Err(_err) => false,
            })
            .ok_or_else(|| ApiError::forbidden(MSG_LORA_PATH_REJECTED))?
    };

    let sym_meta = std::fs::symlink_metadata(&resolved_candidate).map_err(|err| {
        tracing::debug!(path = %resolved_candidate.display(), error = %err, "LoRA adapter path metadata failed");
        ApiError::forbidden(MSG_LORA_PATH_REJECTED)
    })?;
    if sym_meta.file_type().is_symlink() {
        return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
    }
    let canon = std::fs::canonicalize(&resolved_candidate).map_err(|err| {
        tracing::debug!(path = %resolved_candidate.display(), error = %err, "LoRA adapter canonicalize failed");
        ApiError::forbidden(MSG_LORA_PATH_REJECTED)
    })?;
    if is_forbidden_host_lora_prefix(&canon) {
        return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
    }
    let contained_in_root = allowed_roots.iter().any(|canon_root| {
        canon.starts_with(canon_root)
            && (verify_no_symlinks_under_root(canon_root, &resolved_candidate)
                || verify_no_symlinks_under_root(canon_root, &canon))
    });
    if !contained_in_root {
        return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
    }

    if canon.is_file() {
        let is_safetensors = canon
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(SAFETENSORS_EXT));
        if !is_safetensors {
            return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
        }
        return Ok(canon);
    }
    if canon.is_dir() {
        let model_file = canon.join(ADAPTER_MODEL_FILENAME);
        let cfg_file = canon.join(ADAPTER_CONFIG_FILENAME);
        let has_valid_artifact = [model_file.as_path(), cfg_file.as_path()]
            .into_iter()
            .any(|p| {
                std::fs::symlink_metadata(p)
                    .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
            });
        if !has_valid_artifact {
            return Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED));
        }
        return Ok(canon);
    }
    Err(ApiError::forbidden(MSG_LORA_PATH_REJECTED))
}

fn redact_adapter_path_for_wire(path: &Path) -> PathBuf {
    path.file_name()
        .map_or_else(|| PathBuf::from("adapter.safetensors"), PathBuf::from)
}

fn sorted_adapters(manager: &AdapterHotSwapManager) -> Vec<AdapterInfo> {
    let mut list = manager.list_adapters();
    for item in &mut list {
        item.path = redact_adapter_path_for_wire(&item.path);
    }
    list.sort_by(|a, b| {
        a.loaded_at_ms
            .cmp(&b.loaded_at_ms)
            .then_with(|| a.name.cmp(&b.name))
    });
    list
}

/// Read the active runtime scale factor for a loaded `LoRA` adapter.
#[must_use]
pub fn lora_adapter_scale(manager: &Arc<AdapterHotSwapManager>, name: &str) -> f32 {
    manager.adapter_scale(name).unwrap_or(DEFAULT_LORA_SCALE)
}

fn set_lora_adapter_scale(manager: &Arc<AdapterHotSwapManager>, name: &str, scale: f32) {
    if let Err(err) = manager.set_adapter_scale(name, scale) {
        tracing::debug!(adapter = %name, error = %err, "set_adapter_scale skipped for unloaded adapter");
    }
}

fn build_lora_scale_entries(manager: &Arc<AdapterHotSwapManager>) -> Vec<LoraAdapterScaleEntry> {
    sorted_adapters(manager)
        .into_iter()
        .enumerate()
        .map(|(id, info)| {
            let scale = lora_adapter_scale(manager, &info.name);
            let invocation_tokens = info.activation.invocation_tokens().map(<[u32]>::to_vec);
            LoraAdapterScaleEntry {
                id,
                name: info.name,
                path: info.path.to_string_lossy().into_owned(),
                scale,
                invocation_tokens,
            }
        })
        .collect()
}

/// Validate a per-request `lora` adapter list against currently loaded adapters (`L145.D.2`).
///
/// # Errors
/// Returns [`ApiError`] (`400 Bad Request`) if any referenced adapter ID or name is not loaded
/// or if any scale is non-finite.
pub fn validate_request_lora_adapters(
    manager: &AdapterHotSwapManager,
    request_lora: Option<&[RequestLoraAdapter]>,
) -> Result<(), ApiError> {
    if let Some(overrides) = request_lora {
        manager
            .resolve_effective_adapters(Some(overrides))
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    Ok(())
}

/// Handle `POST /v1/lora/load`.
///
/// # Errors
/// Returns [`ApiError`] if adapter validation, file reading, or registration fails.
pub async fn handle_load_lora(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<LoadLoraRequest>,
) -> Result<Json<LoadLoraResponse>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(&state, client.as_ref().map(|Extension(c)| c))
    {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids loading LoRA adapters",
        ));
    }
    validate_adapter_name(&req.name)?;
    let initial_scale = req.scale.unwrap_or(DEFAULT_LORA_SCALE);
    if !initial_scale.is_finite() {
        return Err(ApiError::bad_request(
            "LoRA adapter scale must be a finite floating-point number",
        ));
    }
    let activation_override = req.invocation_tokens.map(|tokens| {
        if tokens.is_empty() {
            LoraActivation::Always
        } else {
            LoraActivation::AfterInvocation {
                invocation_tokens: tokens,
            }
        }
    });
    let state_for_load = Arc::clone(&state);
    let raw_path = req.path;
    let adapter_name = req.name;
    let target_layers = req.target_layers;
    let mut adapter = tokio::task::spawn_blocking(move || -> Result<AdapterInfo, ApiError> {
        let validated_path = validate_safe_lora_adapter_path(&state_for_load, &raw_path)?;
        state_for_load
            .lora_manager
            .load_adapter_with_options(
                adapter_name,
                validated_path,
                target_layers,
                activation_override,
                initial_scale,
            )
            .map_err(|e| ApiError::bad_request(e.to_string()))
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("LoRA adapter blocking load failed: {join_err}"),
            crate::names::ERROR_TYPE_SERVER,
        )
    })??;
    adapter.path = redact_adapter_path_for_wire(&adapter.path);

    state
        .flight_recorder
        .record(flm_runtime::telemetry::FlightEventKind::AdapterLifecycle {
            name: adapter.name.clone(),
            action: ACTION_LOAD.to_owned(),
        });

    Ok(Json(LoadLoraResponse {
        success: true,
        adapter,
    }))
}

/// Handle `POST /v1/lora/unload`.
///
/// # Errors
/// Returns [`ApiError`] if the adapter is not found or cannot be unloaded.
pub async fn handle_unload_lora(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(req): Json<UnloadLoraRequest>,
) -> Result<Json<UnloadLoraResponse>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(&state, client.as_ref().map(|Extension(c)| c))
    {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids unloading LoRA adapters",
        ));
    }
    state
        .lora_manager
        .unload_adapter(&req.name)
        .map_err(|e| ApiError::not_found(e.to_string()))?;

    state
        .flight_recorder
        .record(flm_runtime::telemetry::FlightEventKind::AdapterLifecycle {
            name: req.name.clone(),
            action: ACTION_UNLOAD.to_owned(),
        });

    Ok(Json(UnloadLoraResponse {
        success: true,
        name: req.name,
    }))
}

/// Handle `GET /v1/lora/list`.
pub async fn handle_list_lora(State(state): State<Arc<AppState>>) -> Json<ListLoraResponse> {
    let adapters = sorted_adapters(&state.lora_manager);
    Json(ListLoraResponse {
        total: adapters.len(),
        adapters,
    })
}

/// Handle `GET /lora-adapters` (`llama-server` parity endpoint).
pub async fn handle_get_lora_adapters(
    State(state): State<Arc<AppState>>,
) -> Json<Vec<LoraAdapterScaleEntry>> {
    Json(build_lora_scale_entries(&state.lora_manager))
}

/// Handle `POST /lora-adapters` (`llama-server` parity endpoint updating per-adapter `scale: f32`).
///
/// # Errors
/// Returns [`ApiError`] if any requested adapter `id` or `name` does not exist or if `scale` is non-finite.
pub async fn handle_post_lora_adapters(
    State(state): State<Arc<AppState>>,
    client: Option<Extension<AuthenticatedClient>>,
    Json(patches): Json<Vec<LoraAdapterScalePatch>>,
) -> Result<Json<Vec<LoraAdapterScaleEntry>>, ApiError> {
    if !crate::api::flm::client_allows_mcp_or_scripts(&state, client.as_ref().map(|Extension(c)| c))
    {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids modifying LoRA adapter scales",
        ));
    }
    let current = sorted_adapters(&state.lora_manager);
    for patch in &patches {
        if !patch.scale.is_finite() {
            return Err(ApiError::bad_request(
                "LoRA adapter scale must be a finite floating-point number",
            ));
        }
        let target_name = if let Some(id) = patch.id {
            current
                .get(id)
                .map(|a| a.name.clone())
                .ok_or_else(|| ApiError::not_found(format!("LoRA adapter id {id} not found")))?
        } else if let Some(ref name) = patch.name {
            if current.iter().any(|a| a.name == *name) {
                name.clone()
            } else {
                return Err(ApiError::not_found(format!(
                    "LoRA adapter '{name}' not found"
                )));
            }
        } else {
            return Err(ApiError::bad_request(
                "LoRA adapter scale update entry must specify 'id' or 'name'",
            ));
        };

        set_lora_adapter_scale(&state.lora_manager, &target_name, patch.scale);
        state
            .flight_recorder
            .record(flm_runtime::telemetry::FlightEventKind::AdapterLifecycle {
                name: target_name,
                action: ACTION_SCALE.to_owned(),
            });
    }

    Ok(Json(build_lora_scale_entries(&state.lora_manager)))
}
