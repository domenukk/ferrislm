//! Authenticated flow-controlled P2P LAN model shard inventory and byte-range streaming endpoints
//! (`GET /v1/flm/shards/inventory` and `GET /v1/flm/shards/range`).
//!
//! Security and memory invariants:
//! - Strictly confined to `canonicalize(state.models_dir)`; rejects `..`, leading `/`, `\`, NUL,
//!   hidden segments, symlink escapes (`403`), and non-shard extensions (`400`).
//! - Enforces `end > start`, `end <= file_len`, and `end - start <= 8 MiB` (`P2P_SHARD_MAX_WINDOW_BYTES`).
//! - Streams disk bytes in `64 KiB` (`P2P_SHARD_STREAM_CHUNK_BYTES`) chunks into `axum::body::Body`
//!   so peak server RAM per concurrent peer transfer is strictly `64 KiB`.
//! - Automatically pauses shard serving when `placement.p2p_shard_sharing == false`, `models_dir`
//!   is unset, or a mobile worker is thermally throttling or on low unplugged battery (`< 30%`).

#![forbid(unsafe_code)]

use std::{
    io::SeekFrom,
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    Json,
    body::{Body, Bytes},
    extract::{Query, State},
    http::{
        HeaderValue, StatusCode,
        header::{CONTENT_LENGTH, CONTENT_TYPE},
    },
    response::Response,
};
use flm_engine::device::CONTENT_TYPE_OCTET_STREAM;
use flm_runtime::p2p_shard::{
    HEADER_RANGE_SHA256, HEADER_SHARD_TOTAL_SIZE, P2P_SHARD_MAX_WINDOW_BYTES,
    P2P_SHARD_MIN_UNPLUGGED_BATTERY_PERCENT, P2P_SHARD_STREAM_CHUNK_BYTES, ShardFileDescriptor,
    ShardInventoryResponse, format_sha256_hex, validate_relative_model_subdir,
    validate_shard_filename,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};

use crate::{error::ApiError, names, state::AppState};

/// Query parameters for `GET /v1/flm/shards/inventory?model=<rel_subdir>`.
#[derive(Debug, Deserialize)]
pub struct ShardInventoryQuery {
    /// Relative model directory path confined beneath `models_dir`.
    pub model: String,
}

/// Query parameters for `GET /v1/flm/shards/range`.
#[derive(Debug, Deserialize)]
pub struct ShardRangeQuery {
    /// Relative model directory path confined beneath `models_dir`.
    pub model: String,
    /// Basename shard file (`.safetensors`, `.gguf`, `.strata`, or `model.safetensors.index.json`).
    pub file: String,
    /// Inclusive starting byte offset.
    pub start: u64,
    /// Exclusive ending byte offset (`start < end <= file_len`, `end - start <= 8 MiB`).
    pub end: u64,
    /// Optional caller-advertised flow-control window cap in bytes (`1..=8 MiB`).
    #[serde(default)]
    pub window: Option<usize>,
    /// When `Some(1)`, computes and attaches a streaming `x-flm-range-sha256` response header.
    #[serde(default)]
    pub sha256: Option<u8>,
}

fn active_models_dir(state: &AppState) -> Option<&Path> {
    if !state.placement.p2p_shard_sharing {
        return None;
    }
    if let Some(power) = state.config.device_power_snapshot() {
        let low_unplugged =
            !power.is_charging && power.battery_percent < P2P_SHARD_MIN_UNPLUGGED_BATTERY_PERCENT;
        if power.thermal_throttling || low_unplugged {
            return None;
        }
    }
    state.models_dir.as_deref()
}

async fn ensure_no_symlink_escape(
    canon_root: &Path,
    candidate: &Path,
    missing_ok: bool,
) -> Result<Option<PathBuf>, ApiError> {
    match tokio::fs::canonicalize(candidate).await {
        Ok(canon) => {
            if !canon.starts_with(canon_root) {
                return Err(ApiError::forbidden(
                    "shard path escapes configured models_dir confinement",
                ));
            }
            Ok(Some(canon))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            match tokio::fs::symlink_metadata(candidate).await {
                Ok(meta) if meta.file_type().is_symlink() => Err(ApiError::forbidden(
                    "dangling symlink inside models_dir is not permitted",
                )),
                Ok(_meta) => missing_ok
                    .then_some(None)
                    .ok_or_else(|| ApiError::not_found("requested model shard not found")),
                Err(_missing) => missing_ok
                    .then_some(None)
                    .ok_or_else(|| ApiError::not_found("requested model shard not found")),
            }
        }
        Err(err) => Err(ApiError::internal(
            format!("failed resolving confined shard path: {err}"),
            names::ERROR_TYPE_SERVER,
        )),
    }
}

/// Handles `GET /v1/flm/shards/inventory?model=<rel_subdir>`.
///
/// # Errors
/// Returns `400` on invalid `model` path and `403` if a symlink escapes `models_dir`.
pub async fn handle_shards_inventory(
    Query(query): Query<ShardInventoryQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<ShardInventoryResponse>, ApiError> {
    let rel_model = validate_relative_model_subdir(&query.model)
        .map_err(|err| ApiError::invalid_parameter("model", err.to_string()))?;
    let Some(models_dir) = active_models_dir(&state) else {
        return Ok(Json(ShardInventoryResponse {
            serving_enabled: false,
            files: Vec::new(),
        }));
    };
    let canon_root = match tokio::fs::canonicalize(models_dir).await {
        Ok(root) => root,
        Err(err) => {
            tracing::debug!(error = %err, "P2P shard inventory models_dir unavailable");
            return Ok(Json(ShardInventoryResponse {
                serving_enabled: false,
                files: Vec::new(),
            }));
        }
    };
    let candidate_dir = canon_root.join(&rel_model);
    let Some(canon_dir) = ensure_no_symlink_escape(&canon_root, &candidate_dir, true).await? else {
        return Ok(Json(ShardInventoryResponse {
            serving_enabled: true,
            files: Vec::new(),
        }));
    };
    let dir_meta = tokio::fs::metadata(&canon_dir)
        .await
        .map_err(ApiError::Io)?;
    if !dir_meta.is_dir() {
        return Err(ApiError::bad_request(
            "requested model path is not a directory",
        ));
    }

    let mut entries = tokio::fs::read_dir(&canon_dir)
        .await
        .map_err(ApiError::Io)?;
    let mut files = Vec::new();
    while let Some(entry) = entries.next_entry().await.map_err(ApiError::Io)? {
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            continue;
        };
        if let Err(_disallowed) = validate_shard_filename(name, false) {
            continue;
        }
        let entry_path = entry.path();
        let Ok(canon_file) = tokio::fs::canonicalize(&entry_path).await else {
            continue;
        };
        if !canon_file.starts_with(&canon_root) {
            continue;
        }
        let Ok(meta) = tokio::fs::metadata(&canon_file).await else {
            continue;
        };
        if meta.is_file() {
            files.push(ShardFileDescriptor {
                name: name.to_owned(),
                size_bytes: meta.len(),
            });
        }
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Json(ShardInventoryResponse {
        serving_enabled: true,
        files,
    }))
}

fn validate_range_window(query: &ShardRangeQuery) -> Result<u64, ApiError> {
    if query.end <= query.start {
        return Err(ApiError::invalid_parameter(
            "end",
            format!(
                "end ({}) must be strictly greater than start ({})",
                query.end, query.start
            ),
        ));
    }
    let span = query.end - query.start;
    if span > P2P_SHARD_MAX_WINDOW_BYTES {
        return Err(ApiError::invalid_parameter(
            "end",
            format!(
                "requested byte span ({span} B) exceeds maximum window ({P2P_SHARD_MAX_WINDOW_BYTES} B)"
            ),
        ));
    }
    if let Some(window) = query.window {
        let window_u64 = window as u64;
        if window_u64 == 0 || window_u64 > P2P_SHARD_MAX_WINDOW_BYTES {
            return Err(ApiError::invalid_parameter(
                "window",
                format!("window ({window} B) must lie in 1..={P2P_SHARD_MAX_WINDOW_BYTES}"),
            ));
        }
        if span > window_u64 {
            return Err(ApiError::invalid_parameter(
                "end",
                format!("requested byte span ({span} B) exceeds window ({window} B)"),
            ));
        }
    }
    Ok(span)
}

async fn compute_streaming_range_sha256(
    file: &mut tokio::fs::File,
    start: u64,
    span: u64,
) -> Result<String, ApiError> {
    file.seek(SeekFrom::Start(start))
        .await
        .map_err(ApiError::Io)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; P2P_SHARD_STREAM_CHUNK_BYTES];
    let mut remaining = span;
    while remaining > 0 {
        let want = match usize::try_from(remaining) {
            Ok(r) => r.min(buf.len()),
            Err(_overflow) => buf.len(),
        };
        let Some(dst) = buf.get_mut(..want) else {
            break;
        };
        let n = file.read(dst).await.map_err(ApiError::Io)?;
        if n == 0 {
            return Err(ApiError::internal(
                "shard file truncated during streaming SHA-256 read",
                names::ERROR_TYPE_SERVER,
            ));
        }
        if let Some(read_slice) = dst.get(..n) {
            hasher.update(read_slice);
        }
        remaining = remaining.saturating_sub(n as u64);
    }
    let digest = hasher.finalize();
    let mut arr = [0_u8; 32];
    arr.copy_from_slice(&digest);
    Ok(format_sha256_hex(&arr))
}

/// Handles `GET /v1/flm/shards/range` streaming `64 KiB` chunks within a `<= 8 MiB` window.
///
/// # Errors
/// Returns `400` on invalid path/extension/range/window, `403` on symlink escape or disabled
/// serving, and `404` when the shard file is absent.
pub async fn handle_shards_range(
    Query(query): Query<ShardRangeQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, ApiError> {
    let rel_model = validate_relative_model_subdir(&query.model)
        .map_err(|err| ApiError::invalid_parameter("model", err.to_string()))?;
    let clean_file = validate_shard_filename(&query.file, true)
        .map_err(|err| ApiError::invalid_parameter("file", err.to_string()))?;
    let span = validate_range_window(&query)?;

    let Some(models_dir) = active_models_dir(&state) else {
        return Err(ApiError::forbidden(
            "P2P shard serving is disabled or paused by mobile battery/thermal guardrails",
        ));
    };
    let canon_root = tokio::fs::canonicalize(models_dir)
        .await
        .map_err(|err| ApiError::not_found(format!("configured models_dir unavailable: {err}")))?;
    let candidate_dir = canon_root.join(&rel_model);
    let Some(canon_dir) = ensure_no_symlink_escape(&canon_root, &candidate_dir, false).await?
    else {
        return Err(ApiError::not_found("model directory not found"));
    };
    let candidate_file = canon_dir.join(clean_file);
    let Some(canon_file) = ensure_no_symlink_escape(&canon_root, &candidate_file, false).await?
    else {
        return Err(ApiError::not_found("shard file not found"));
    };

    let mut file = tokio::fs::File::open(&canon_file)
        .await
        .map_err(ApiError::Io)?;
    let meta = file.metadata().await.map_err(ApiError::Io)?;
    if !meta.is_file() {
        return Err(ApiError::bad_request(
            "requested shard target is not a regular file",
        ));
    }
    let total_size = meta.len();
    if query.end > total_size {
        return Err(ApiError::invalid_parameter(
            "end",
            format!(
                "end ({}) exceeds shard file size ({total_size} B)",
                query.end
            ),
        ));
    }

    let maybe_sha256 = if query.sha256 == Some(1) {
        Some(compute_streaming_range_sha256(&mut file, query.start, span).await?)
    } else {
        None
    };

    file.seek(SeekFrom::Start(query.start))
        .await
        .map_err(ApiError::Io)?;
    let reader = file.take(span);
    let stream = futures::stream::unfold(
        (reader, vec![0_u8; P2P_SHARD_STREAM_CHUNK_BYTES]),
        |(mut limited, mut buf)| async move {
            match limited.read(&mut buf).await {
                Ok(0) => None,
                Ok(n) => {
                    let chunk = Bytes::copy_from_slice(buf.get(..n).unwrap_or(&[]));
                    Some((Ok::<Bytes, std::io::Error>(chunk), (limited, buf)))
                }
                Err(err) => Some((Err(err), (limited, buf))),
            }
        },
    );

    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    headers.insert(CONTENT_LENGTH, HeaderValue::from(span));
    headers.insert(HEADER_SHARD_TOTAL_SIZE, HeaderValue::from(total_size));
    if let Some(hex_sha) = maybe_sha256 {
        match HeaderValue::from_str(&hex_sha) {
            Ok(val) => {
                headers.insert(HEADER_RANGE_SHA256, val);
            }
            Err(err) => tracing::warn!(error = %err, "Invalid hex SHA-256 header value"),
        }
    }
    Ok(response)
}
