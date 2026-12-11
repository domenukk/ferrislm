//! `llama.cpp`-server execution slot inspection and KV state persistence (`GET /slots`, `POST /slots/{id}`).
//!
//! Implements `docs/design/llama_cpp_parity.md` §6.1, §8.5, and §8.6 (`L137.F.1`):
//! - `GET /slots` returning slot execution descriptors
//! - `POST /slots/{id}?action=save|restore|erase` backed by [`flm_runtime::tiered_state::ColdSpillStore`]
//! - Strict `slot_save_dir` path traversal containment (`validate_slot_filename`, `resolve_slot_save_path`)

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, RwLock},
    time::Instant,
};

use axum::{
    Json,
    body::Bytes,
    extract::{Path as AxumPath, Query, State},
    response::{IntoResponse, Response},
};
use flm_runtime::{
    SessionId,
    tiered_state::{ColdSpillStore, WarmGqaLayer, WarmStatePayload},
};
use serde::{Deserialize, Serialize};

use crate::{api::llamacpp::dto::LlamaCppSlotInfo, error::ApiError, names, state::AppState};

/// Default token count recorded when saving an active slot without an explicit token buffer.
const DEFAULT_SLOT_SNAPSHOT_TOKENS: usize = 64;

/// Maximum allowed token count when saving a slot state snapshot (`65_536` tokens).
pub const MAX_SLOT_SAVE_TOKENS: usize = 65_536;

/// Query string parameters for `POST /slots/{id}?action=save|restore|erase`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotActionQuery {
    /// Action to perform on the target slot (`"save"`, `"restore"`, or `"erase"`).
    #[serde(default)]
    pub action: String,
    /// Optional filename query fallback when not provided in the JSON body.
    #[serde(default)]
    pub filename: Option<String>,
}

/// Optional JSON request body for `POST /slots/{id}?action=save|restore|erase`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotActionRequest {
    /// Basename of the slot snapshot file inside `slot_save_dir`.
    #[serde(default)]
    pub filename: Option<String>,
    /// Optional explicit token count for the slot state being saved.
    #[serde(default)]
    pub n_tokens: Option<usize>,
    /// Optional raw KV cache payload bytes to persist in the slot snapshot.
    #[serde(default)]
    pub kv_data: Option<Vec<u8>>,
}

/// Timing breakdown for `POST /slots/{id}?action=save`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotSaveTimings {
    /// Elapsed save duration in milliseconds.
    pub save_ms: f64,
}

/// Response payload for `POST /slots/{id}?action=save`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotSaveResponse {
    /// Slot identifier.
    pub id_slot: usize,
    /// Validated filename within `slot_save_dir`.
    pub filename: String,
    /// Number of tokens saved in the snapshot.
    pub n_saved: usize,
    /// Number of bytes written to the snapshot file on disk.
    pub n_written: usize,
    /// Save timing metrics.
    pub timings: SlotSaveTimings,
}

/// Timing breakdown for `POST /slots/{id}?action=restore`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotRestoreTimings {
    /// Elapsed restore duration in milliseconds.
    pub restore_ms: f64,
}

/// Response payload for `POST /slots/{id}?action=restore`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotRestoreResponse {
    /// Slot identifier.
    pub id_slot: usize,
    /// Validated filename within `slot_save_dir`.
    pub filename: String,
    /// Number of tokens restored into the slot.
    pub n_restored: usize,
    /// Number of bytes read from the snapshot file on disk.
    pub n_read: usize,
    /// Restore timing metrics.
    pub timings: SlotRestoreTimings,
}

/// Response payload for `POST /slots/{id}?action=erase`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotEraseResponse {
    /// Slot identifier.
    pub id_slot: usize,
    /// Number of cached tokens erased from the slot.
    pub n_erased: usize,
}

#[derive(Debug, Clone)]
struct InMemorySlotState {
    payload: WarmStatePayload,
    last_saved_path: Option<PathBuf>,
}

#[derive(Debug, Default)]
struct SlotPersistenceRegistry {
    save_dirs: HashMap<u64, PathBuf>,
    slots: HashMap<(u64, usize), InMemorySlotState>,
}

fn slot_registry() -> &'static RwLock<SlotPersistenceRegistry> {
    static REGISTRY: OnceLock<RwLock<SlotPersistenceRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(SlotPersistenceRegistry::default()))
}

fn state_key(state: &Arc<AppState>) -> u64 {
    state.state_id()
}

pub(crate) fn remove_slot_persistence_for_state_id(state_id: u64) {
    let mut guard = match slot_registry().write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.save_dirs.remove(&state_id);
    guard.slots.retain(|(id, _slot_idx), _| *id != state_id);
}

/// Configure a custom `slot_save_dir` directory for the given [`AppState`] instance.
pub fn set_slot_save_dir_for_state(state: &Arc<AppState>, dir: PathBuf) {
    let key = state_key(state);
    match slot_registry().write() {
        Ok(mut guard) => {
            guard.save_dirs.insert(key, dir);
        }
        Err(poisoned) => {
            tracing::warn!("SlotPersistenceRegistry write lock poisoned: {poisoned}");
            poisoned.into_inner().save_dirs.insert(key, dir);
        }
    }
}

/// Return the configured `slot_save_dir` for the given [`AppState`] instance.
#[must_use]
pub fn slot_save_dir_for_state(state: &Arc<AppState>) -> PathBuf {
    let key = state_key(state);
    let existing = match slot_registry().read() {
        Ok(guard) => guard.save_dirs.get(&key).cloned(),
        Err(poisoned) => {
            tracing::warn!("SlotPersistenceRegistry read lock poisoned: {poisoned}");
            poisoned.into_inner().save_dirs.get(&key).cloned()
        }
    };
    if let Some(dir) = existing {
        return dir;
    }
    let default_dir = std::env::var_os("FLM_SLOT_SAVE_DIR").map_or_else(
        || std::env::temp_dir().join(format!("flm_slot_saves_{key:x}")),
        PathBuf::from,
    );
    set_slot_save_dir_for_state(state, default_dir.clone());
    default_dir
}

/// Validate that a slot snapshot `filename` is a strict basename matching `[A-Za-z0-9_.-]+`
/// with no path separators or `..` segments (`docs/design/llama_cpp_parity.md` §8.5).
///
/// # Errors
/// Returns `400 Bad Request` ([`ApiError::BadRequest`]) if `filename` is empty, contains `..`,
/// `/`, `\`, or any character outside `[A-Za-z0-9_.-]`.
pub fn validate_slot_filename(filename: &str) -> Result<&str, ApiError> {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "Slot snapshot filename must not be empty",
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(ApiError::bad_request(
            "Invalid slot filename: path traversal ('..') is forbidden",
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return Err(ApiError::bad_request(
            "Invalid slot filename: path separators ('/' or '\\') are forbidden",
        ));
    }
    if !trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-'))
    {
        return Err(ApiError::bad_request(
            "Invalid slot filename: only [A-Za-z0-9_.-] characters are permitted",
        ));
    }
    Ok(trimmed)
}

/// Resolve and canonicalize a slot snapshot file path inside `slot_save_dir`, enforcing
/// strict directory containment (`docs/design/llama_cpp_parity.md` §8.5).
///
/// # Errors
/// Returns [`ApiError`] if `filename` fails [`validate_slot_filename`], if `slot_save_dir`
/// cannot be created/canonicalized, or if the target escapes `slot_save_dir`.
pub fn resolve_slot_save_path(slot_save_dir: &Path, filename: &str) -> Result<PathBuf, ApiError> {
    let clean_name = validate_slot_filename(filename)?;
    std::fs::create_dir_all(slot_save_dir).map_err(|e| {
        ApiError::internal(
            format!("Failed to create slot_save_dir: {e}"),
            names::ERROR_TYPE_SERVER,
        )
    })?;
    let canonical_dir = slot_save_dir.canonicalize().map_err(|e| {
        ApiError::internal(
            format!("Failed to canonicalize slot_save_dir: {e}"),
            names::ERROR_TYPE_SERVER,
        )
    })?;
    let target = canonical_dir.join(clean_name);
    if target.parent() != Some(canonical_dir.as_path()) || !target.starts_with(&canonical_dir) {
        return Err(ApiError::bad_request(
            "Invalid slot filename: resolved path escapes slot_save_dir",
        ));
    }
    match std::fs::symlink_metadata(&target) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(ApiError::bad_request(
                "Invalid slot filename: symlinks inside slot_save_dir are forbidden",
            ));
        }
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, "Target slot path does not exist yet");
        }
    }
    Ok(target)
}

fn parse_slot_action_body(body: &Bytes) -> Result<SlotActionRequest, ApiError> {
    if body.is_empty() || body.iter().all(u8::is_ascii_whitespace) {
        return Ok(SlotActionRequest::default());
    }
    serde_json::from_slice(body)
        .map_err(|e| ApiError::bad_request(format!("Invalid slot action JSON body: {e}")))
}

/// Handle `GET /slots` request returning active slot execution status.
pub async fn handle_slots(State(state): State<Arc<AppState>>) -> Json<Vec<LlamaCppSlotInfo>> {
    let is_processing = state.is_inference_active();
    let slot_state = if is_processing {
        names::SLOT_STATE_PROCESSING
    } else {
        names::SLOT_STATE_IDLE
    };
    Json(vec![LlamaCppSlotInfo {
        id: 0,
        id_task: usize::from(is_processing),
        state: slot_state,
        is_processing,
        model: state.backend.model_name().to_owned(),
        n_ctx: state.config.max_tokens_cap,
    }])
}

fn build_slot_warm_payload(n_tokens: usize, kv_data: Option<&[u8]>) -> WarmStatePayload {
    let clamped_tokens = n_tokens.min(MAX_SLOT_SAVE_TOKENS);
    let gqa_layers = match kv_data {
        Some(bytes) if !bytes.is_empty() => {
            let kv_f32: Vec<f32> = bytes.iter().map(|&b| f32::from(b)).collect();
            let elem_len = kv_f32.len();
            vec![WarmGqaLayer {
                layer_idx: 0,
                kv_heads: 1,
                head_dim: elem_len,
                max_seq_len: 1,
                len: 1,
                precision: flm_common::KvPrecision::F32,
                k: kv_f32,
                v: Vec::new(),
            }]
        }
        _ => Vec::new(),
    };
    WarmStatePayload {
        step: clamped_tokens,
        token_history: Vec::new(),
        total_layers: gqa_layers.len(),
        kda_layers: Vec::new(),
        mla_layers: Vec::new(),
        gqa_layers,
        prev_topk: Vec::new(),
        last_logits_bf16: Vec::new(),
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        force_cpu: false,
        last_hidden: Vec::new(),
    }
}

fn store_slot_state(key: (u64, usize), payload: WarmStatePayload, target_path: PathBuf) {
    let state = InMemorySlotState {
        payload,
        last_saved_path: Some(target_path),
    };
    match slot_registry().write() {
        Ok(mut guard) => {
            guard.slots.insert(key, state);
        }
        Err(poisoned) => {
            tracing::warn!("SlotPersistenceRegistry write lock poisoned: {poisoned}");
            poisoned.into_inner().slots.insert(key, state);
        }
    }
}

fn execute_slot_save(
    slot_id: usize,
    key: (u64, usize),
    save_dir: &Path,
    cold_store: &ColdSpillStore,
    req: &SlotActionRequest,
    query: &SlotActionQuery,
) -> Result<Response, ApiError> {
    let start = Instant::now();
    let raw_filename = req
        .filename
        .as_deref()
        .or(query.filename.as_deref())
        .ok_or_else(|| ApiError::bad_request("Missing required 'filename' for slot save action"))?;
    let target_path = resolve_slot_save_path(save_dir, raw_filename)?;
    let clean_filename = validate_slot_filename(raw_filename)?.to_owned();

    if let Some(n_tokens) = req.n_tokens
        && n_tokens > MAX_SLOT_SAVE_TOKENS
    {
        return Err(ApiError::BadRequest {
            message: "n_tokens exceeds maximum allowed slot save capacity".to_owned(),
            param: Some("n_tokens".to_owned()),
            code: None,
        });
    }

    let existing_payload = match slot_registry().read() {
        Ok(guard) => guard.slots.get(&key).map(|s| s.payload.clone()),
        Err(poisoned) => {
            tracing::warn!("SlotPersistenceRegistry read lock poisoned: {poisoned}");
            poisoned
                .into_inner()
                .slots
                .get(&key)
                .map(|s| s.payload.clone())
        }
    };

    let payload = if let Some(n_tokens) = req.n_tokens {
        build_slot_warm_payload(n_tokens, req.kv_data.as_deref())
    } else if let Some(existing) = existing_payload {
        existing
    } else {
        build_slot_warm_payload(DEFAULT_SLOT_SNAPSHOT_TOKENS, req.kv_data.as_deref())
    };

    let session_id = SessionId::new(format!("slot_{slot_id}"));
    let prefix_hash = match u64::try_from(slot_id) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "slot_id exceeded u64 capacity");
            0
        }
    };
    let (spilled_path, bytes_written) = cold_store
        .spill(&session_id, prefix_hash, &payload)
        .map_err(|e| {
            ApiError::internal(
                format!("Failed to spill slot state to disk: {e}"),
                names::ERROR_TYPE_SERVER,
            )
        })?;

    if spilled_path != target_path {
        std::fs::rename(&spilled_path, &target_path).map_err(|e| {
            ApiError::internal(
                format!("Failed to finalize slot snapshot file: {e}"),
                names::ERROR_TYPE_SERVER,
            )
        })?;
    }

    let n_saved = payload.step.max(payload.token_history.len());
    store_slot_state(key, payload, target_path);

    let save_ms = start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    Ok(Json(SlotSaveResponse {
        id_slot: slot_id,
        filename: clean_filename,
        n_saved,
        n_written: bytes_written,
        timings: SlotSaveTimings { save_ms },
    })
    .into_response())
}

fn execute_slot_restore(
    slot_id: usize,
    key: (u64, usize),
    save_dir: &Path,
    cold_store: &ColdSpillStore,
    req: &SlotActionRequest,
    query: &SlotActionQuery,
) -> Result<Response, ApiError> {
    let start = Instant::now();
    let raw_filename = req
        .filename
        .as_deref()
        .or(query.filename.as_deref())
        .ok_or_else(|| {
            ApiError::bad_request("Missing required 'filename' for slot restore action")
        })?;
    let target_path = resolve_slot_save_path(save_dir, raw_filename)?;
    let clean_filename = validate_slot_filename(raw_filename)?.to_owned();

    if !target_path.exists() {
        return Err(ApiError::not_found(format!(
            "Slot snapshot file '{clean_filename}' not found"
        )));
    }

    let file_meta = std::fs::metadata(&target_path).map_err(|e| {
        ApiError::internal(
            format!("Failed to read slot snapshot metadata: {e}"),
            names::ERROR_TYPE_SERVER,
        )
    })?;
    let n_read = match usize::try_from(file_meta.len()) {
        Ok(len) => len,
        Err(err) => {
            tracing::warn!(error = %err, "Slot snapshot length exceeds usize");
            0
        }
    };
    let payload = cold_store.load(&target_path).map_err(|e| {
        ApiError::bad_request(format!(
            "Failed to load slot snapshot '{clean_filename}': {e}"
        ))
    })?;
    let n_restored = payload.step.max(payload.token_history.len());
    store_slot_state(key, payload, target_path);

    let restore_ms = start.elapsed().as_secs_f64() * names::MILLIS_PER_SEC_F64;
    Ok(Json(SlotRestoreResponse {
        id_slot: slot_id,
        filename: clean_filename,
        n_restored,
        n_read,
        timings: SlotRestoreTimings { restore_ms },
    })
    .into_response())
}

fn execute_slot_erase(
    slot_id: usize,
    key: (u64, usize),
    save_dir: &Path,
    cold_store: &ColdSpillStore,
    req: &SlotActionRequest,
    query: &SlotActionQuery,
) -> Result<Response, ApiError> {
    let explicit_file = req.filename.as_deref().or(query.filename.as_deref());
    let explicit_target = match explicit_file {
        Some(raw_name) if !raw_name.trim().is_empty() => {
            Some(resolve_slot_save_path(save_dir, raw_name)?)
        }
        _ => None,
    };

    let removed_entry = match slot_registry().write() {
        Ok(mut guard) => guard.slots.remove(&key),
        Err(poisoned) => {
            tracing::warn!("SlotPersistenceRegistry write lock poisoned: {poisoned}");
            poisoned.into_inner().slots.remove(&key)
        }
    };

    let mut n_erased = removed_entry.as_ref().map_or(0, |entry| {
        entry.payload.step.max(entry.payload.token_history.len())
    });

    let path_to_remove =
        explicit_target.or_else(|| removed_entry.and_then(|entry| entry.last_saved_path));
    if let Some(path) = path_to_remove
        && path.exists()
    {
        if n_erased == 0 {
            match cold_store.load(&path) {
                Ok(loaded) => {
                    n_erased = loaded.step.max(loaded.token_history.len());
                }
                Err(err) => {
                    tracing::debug!(error = %err, "Could not inspect slot file before erase");
                }
            }
        }
        cold_store.remove(&path).map_err(|e| {
            ApiError::internal(
                format!("Failed to erase slot snapshot file: {e}"),
                names::ERROR_TYPE_SERVER,
            )
        })?;
    }

    Ok(Json(SlotEraseResponse {
        id_slot: slot_id,
        n_erased,
    })
    .into_response())
}

/// Handle `POST /slots/{id}?action=save|restore|erase`.
///
/// # Errors
/// Returns [`ApiError`] if `action` is unsupported, `filename` fails containment validation,
/// or [`ColdSpillStore`] persistence fails.
pub async fn handle_slot_action(
    State(state): State<Arc<AppState>>,
    AxumPath(slot_id): AxumPath<usize>,
    Query(query): Query<SlotActionQuery>,
    body: Bytes,
) -> Result<Response, ApiError> {
    let req = parse_slot_action_body(&body)?;
    let action = query.action.trim().to_ascii_lowercase();
    let save_dir = slot_save_dir_for_state(&state);
    let cold_store = ColdSpillStore::new(Some(save_dir.clone()));
    let key = (state_key(&state), slot_id);

    match action.as_str() {
        "save" => execute_slot_save(slot_id, key, &save_dir, &cold_store, &req, &query),
        "restore" => execute_slot_restore(slot_id, key, &save_dir, &cold_store, &req, &query),
        "erase" => execute_slot_erase(slot_id, key, &save_dir, &cold_store, &req, &query),
        other => Err(ApiError::bad_request(format!(
            "Unsupported slot action '{other}'; expected 'save', 'restore', or 'erase'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_execute_slot_save_rejects_oversized_n_tokens() {
        let save_dir = std::env::temp_dir().join("flm_slot_save_bounds_test");
        let cold_store = ColdSpillStore::new(Some(save_dir.clone()));
        let req = SlotActionRequest {
            filename: Some("test_slot.bin".to_owned()),
            n_tokens: Some(MAX_SLOT_SAVE_TOKENS + 1),
            kv_data: None,
        };
        let query = SlotActionQuery {
            action: "save".to_owned(),
            filename: None,
        };
        let err = execute_slot_save(0, (1_u64, 0), &save_dir, &cold_store, &req, &query)
            .expect_err("oversized n_tokens must be rejected");
        assert_eq!(err.http_status(), http::StatusCode::BAD_REQUEST);
        let resp = err.to_error_response();
        assert_eq!(resp.error.param.as_deref(), Some("n_tokens"));
    }
}
