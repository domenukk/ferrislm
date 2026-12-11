//! Streaming disk-backed layer acquisition and symlink-safe atomic persistence for [`crate::ollama`].

use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest as _, Sha256};

use crate::{
    bridge::RangeRequestHeaders,
    client::HubClient,
    error::{HubError, Result},
    ollama::{
        OllamaDownloadedLayer, OllamaLayerDescriptor, OllamaLayerKind, OllamaModelRef,
        OllamaPullOptions, PulledOllamaModel, fetch_ollama_manifest, is_valid_sha256_hex,
        parse_ollama_params,
    },
    types::HubDownloadProgress,
    uri::ModelSourceUri,
    verify::TransferTimer,
};

static OLLAMA_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

const MAX_OLLAMA_TEXT_LAYER_BYTES: u64 = 4 * 1024 * 1024;
/// Canonical materialized filename for the primary Ollama model weights blob (`L190.A`).
pub(crate) const FILE_OLLAMA_MODEL_GGUF: &str = "model.gguf";
/// Canonical materialized filename for an Ollama multimodal projector blob (`L190.A`).
pub(crate) const FILE_OLLAMA_MMPROJ_GGUF: &str = "mmproj.gguf";
/// Canonical materialized filename for an Ollama speculative draft model blob (`L190.A`).
pub(crate) const FILE_OLLAMA_DRAFT_GGUF: &str = "draft.gguf";
/// Canonical materialized filename for an Ollama `LoRA` adapter blob (`L190.A`).
pub(crate) const FILE_OLLAMA_ADAPTER_GGUF: &str = "adapter.gguf";
/// Persisted Ollama manifest filename (`L190.A`).
pub(crate) const FILE_OLLAMA_MANIFEST_JSON: &str = "ollama_manifest.json";
/// Backwards-compatible manifest filename (`L144.B.2`).
pub(crate) const FILE_LEGACY_MANIFEST_JSON: &str = "manifest.json";
/// Persisted translated chat template filename auto-discovered by `flm-tokenizer` (`L190.A`).
pub(crate) const FILE_OLLAMA_TEMPLATE_MD: &str = "chat_template.tmpl.md";
/// Persisted sampling defaults filename auto-discovered by `flm-common` (`L190.A`).
pub(crate) const FILE_OLLAMA_GENERATION_CONFIG: &str = "generation_config.json";
/// Persisted system prompt text filename (`L190.A`).
pub(crate) const FILE_OLLAMA_SYSTEM_PROMPT: &str = "system_prompt.txt";

pub(crate) fn reject_if_symlink(path: &Path, context: &str) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(HubError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, context),
        }),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(HubError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn compute_existing_file_sha256_hex(path: &Path) -> Result<String> {
    use std::io::Read as _;

    let mut file = std::fs::File::open(path).map_err(|source| HubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| HubError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        if let Some(slice) = buf.get(..n) {
            hasher.update(slice);
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

fn read_optional_small_metadata_blob(path: &Path, load_bytes: bool) -> Result<Vec<u8>> {
    if !load_bytes {
        return Ok(Vec::new());
    }
    let meta = std::fs::symlink_metadata(path).map_err(|source| HubError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(HubError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "refusing to read symlink Ollama metadata blob",
            ),
        });
    }
    if meta.len() > MAX_OLLAMA_TEXT_LAYER_BYTES {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "Ollama metadata layer {} exceeds {} bytes",
                path.display(),
                MAX_OLLAMA_TEXT_LAYER_BYTES
            ),
        });
    }
    std::fs::read(path).map_err(|source| HubError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct OllamaLayerFetchOptions {
    pub(crate) verify_digest: bool,
    pub(crate) needs_in_memory_bytes: bool,
}

pub(crate) async fn fetch_or_load_ollama_layer_blob(
    client: &HubClient,
    model_ref: &OllamaModelRef,
    layer: &OllamaLayerDescriptor,
    blobs_dir: &Path,
    fetch_opts: OllamaLayerFetchOptions,
    mut on_chunk: impl FnMut(u64) + Send,
) -> Result<(PathBuf, Vec<u8>, bool, u64)> {
    use std::io::Write as _;

    let OllamaLayerFetchOptions {
        verify_digest,
        needs_in_memory_bytes,
    } = fetch_opts;

    let raw_digest = &layer.digest;
    let expected_hex = layer.sha256_hex();
    if !is_valid_sha256_hex(expected_hex) {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "invalid SHA-256 layer digest '{raw_digest}' (expected 64 ASCII hex characters)"
            ),
        });
    }
    let blob_file_name = format!("sha256-{}", expected_hex.to_ascii_lowercase());
    let blob_path = blobs_dir.join(&blob_file_name);

    match std::fs::symlink_metadata(&blob_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HubError::Io {
                path: blob_path,
                source: std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "refusing to read or overwrite symlink in Ollama blobs directory",
                ),
            });
        }
        Ok(meta) if meta.is_file() => match compute_existing_file_sha256_hex(&blob_path) {
            Ok(actual_hex) if actual_hex.eq_ignore_ascii_case(expected_hex) => {
                let bytes = read_optional_small_metadata_blob(&blob_path, needs_in_memory_bytes)?;
                return Ok((blob_path, bytes, true, 0));
            }
            Ok(actual_hex) => {
                tracing::warn!(
                    blob = %blob_file_name,
                    expected = %expected_hex,
                    actual = %actual_hex,
                    "Existing blob has invalid SHA-256; deleting and re-downloading"
                );
                if let Err(err) = tokio::fs::remove_file(&blob_path).await {
                    tracing::warn!(path = %blob_path.display(), error = %err, "Failed deleting corrupt existing blob");
                }
            }
            Err(err) => {
                tracing::warn!(path = %blob_path.display(), error = %err, "Failed hashing existing blob");
            }
        },
        Ok(_) => {
            return Err(HubError::Io {
                path: blob_path,
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Ollama blob path is not a regular file",
                ),
            });
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(HubError::Io {
                path: blob_path,
                source,
            });
        }
    }

    let blob_url = model_ref.blob_url(raw_digest, client.config().endpoint_override.as_deref());
    if client.config().offline {
        return Err(HubError::Offline {
            url: blob_url,
            reason: format!("blob {raw_digest} is not cached locally and offline mode is active"),
        });
    }

    let seq = OLLAMA_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = blobs_dir.join(format!(".{blob_file_name}.part.{pid}.{seq}"));
    let mut tmp_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|source| HubError::Io {
            path: tmp_path.clone(),
            source,
        })?;

    let mut hasher = Sha256::new();
    let mut downloaded_len = 0u64;
    let token = client.config().hub_token_for_url(&blob_url);
    let req_headers = RangeRequestHeaders::for_resume(0, None);
    let mut sink_fn = |chunk: &[u8]| -> Result<()> {
        let chunk_len = u64::try_from(chunk.len()).map_err(|err| HubError::InvalidManifest {
            reason: format!(
                "Ollama layer '{blob_file_name}' chunk byte count overflowed u64: {err}"
            ),
        })?;
        let new_downloaded_len =
            downloaded_len
                .checked_add(chunk_len)
                .ok_or_else(|| HubError::InvalidManifest {
                    reason: format!("Ollama layer '{blob_file_name}' byte count overflowed u64"),
                })?;
        if new_downloaded_len > layer.size {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "Ollama layer '{blob_file_name}' stream exceeded declared manifest size ({new_downloaded_len} > {} bytes)",
                    layer.size
                ),
            });
        }
        if needs_in_memory_bytes && new_downloaded_len > MAX_OLLAMA_TEXT_LAYER_BYTES {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "Ollama metadata layer '{blob_file_name}' stream exceeded {MAX_OLLAMA_TEXT_LAYER_BYTES} bytes"
                ),
            });
        }
        tmp_file.write_all(chunk).map_err(|source| HubError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        hasher.update(chunk);
        downloaded_len = new_downloaded_len;
        on_chunk(downloaded_len);
        Ok(())
    };
    let stream_res = client
        .transport()
        .get_range_streaming(&blob_url, &req_headers, token.as_ref(), &mut sink_fn)
        .await;

    if let Err(err) = stream_res {
        drop(tmp_file);
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::trace!(path = %tmp_path.display(), error = %rm_err, "Failed removing incomplete temp blob");
        }
        return Err(err);
    }

    tmp_file.flush().map_err(|source| HubError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    tmp_file.sync_data().map_err(|source| HubError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    drop(tmp_file);

    let computed_hex = hex::encode(hasher.finalize());
    if verify_digest && !computed_hex.eq_ignore_ascii_case(expected_hex) {
        if let Err(err) = std::fs::remove_file(&tmp_path) {
            tracing::debug!(path = %tmp_path.display(), error = %err, "Failed deleting temp blob file on mismatch");
        }
        tracing::warn!(blob = %blob_file_name, expected = %expected_hex, actual = %computed_hex, "SHA-256 digest mismatch for downloaded blob; deleted temp blob file");
        return Err(HubError::ChecksumMismatch {
            path: blob_file_name,
            expected: expected_hex.to_owned(),
            actual: computed_hex,
        });
    }

    if let Err(sym_err) =
        reject_if_symlink(&blob_path, "refusing to rename Ollama blob over symlink")
    {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::trace!(path = %tmp_path.display(), error = %rm_err, "Failed removing temp blob after symlink detection");
        }
        return Err(sym_err);
    }

    std::fs::rename(&tmp_path, &blob_path).map_err(|source| {
        if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
            tracing::trace!(path = %tmp_path.display(), error = %rm_err, "Failed removing unrenamed temp blob");
        }
        HubError::Io {
            path: blob_path.clone(),
            source,
        }
    })?;

    let in_mem = read_optional_small_metadata_blob(&blob_path, needs_in_memory_bytes)?;
    Ok((blob_path, in_mem, false, downloaded_len))
}

#[cfg(unix)]
fn files_share_same_inode(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
const fn files_share_same_inode(_a: &std::fs::Metadata, _b: &std::fs::Metadata) -> bool {
    false
}

/// Materializes a content-addressed Ollama blob (`blobs/sha256-<hex>`) to a `.gguf`-named file
/// in the pulled model directory using a zero-copy hardlink when supported, falling back safely
/// to an atomic copy on filesystems without hardlink support (`L190.A`).
pub(crate) fn materialize_gguf_blob(blob_path: &Path, dest_gguf_path: &Path) -> Result<PathBuf> {
    reject_if_symlink(blob_path, "refusing to materialize symlinked Ollama blob")?;
    reject_if_symlink(
        dest_gguf_path,
        "refusing to overwrite symlinked Ollama .gguf file",
    )?;
    let blob_meta = std::fs::symlink_metadata(blob_path).map_err(|source| HubError::Io {
        path: blob_path.to_path_buf(),
        source,
    })?;
    match std::fs::symlink_metadata(dest_gguf_path) {
        Ok(dest_meta) if dest_meta.is_file() && files_share_same_inode(&blob_meta, &dest_meta) => {
            return Ok(dest_gguf_path.to_path_buf());
        }
        Ok(dest_meta) if dest_meta.is_file() => {
            std::fs::remove_file(dest_gguf_path).map_err(|source| HubError::Io {
                path: dest_gguf_path.to_path_buf(),
                source,
            })?;
        }
        Ok(_) => {
            return Err(HubError::Io {
                path: dest_gguf_path.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Ollama .gguf target path is not a regular file",
                ),
            });
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(HubError::Io {
                path: dest_gguf_path.to_path_buf(),
                source,
            });
        }
    }

    match std::fs::hard_link(blob_path, dest_gguf_path) {
        Ok(()) => Ok(dest_gguf_path.to_path_buf()),
        Err(link_err) => {
            tracing::debug!(
                blob = %blob_path.display(),
                dest = %dest_gguf_path.display(),
                error = %link_err,
                "Hardlink unavailable for Ollama GGUF materialization; copying atomically"
            );
            let seq = OLLAMA_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let pid = std::process::id();
            let file_name = dest_gguf_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(FILE_OLLAMA_MODEL_GGUF);
            let parent = dest_gguf_path.parent().unwrap_or_else(|| Path::new("."));
            let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));
            if let Err(copy_err) = std::fs::copy(blob_path, &tmp_path) {
                if let Err(rm_err) = std::fs::remove_file(&tmp_path)
                    && rm_err.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::trace!(path = %tmp_path.display(), error = %rm_err, "Failed cleaning failed copy temp file");
                }
                return Err(HubError::Io {
                    path: tmp_path,
                    source: copy_err,
                });
            }
            std::fs::rename(&tmp_path, dest_gguf_path).map_err(|source| {
                if let Err(rm_err) = std::fs::remove_file(&tmp_path) {
                    tracing::trace!(path = %tmp_path.display(), error = %rm_err, "Failed cleaning unrenamed copy temp file");
                }
                HubError::Io {
                    path: dest_gguf_path.to_path_buf(),
                    source,
                }
            })?;
            Ok(dest_gguf_path.to_path_buf())
        }
    }
}

#[derive(Debug, Serialize)]
struct PersistedOllamaGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repetition_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_new_tokens: Option<usize>,
}

impl From<&flm_common::sampling::ModelSamplingDefaults> for PersistedOllamaGenerationConfig {
    fn from(defaults: &flm_common::sampling::ModelSamplingDefaults) -> Self {
        Self {
            temperature: defaults.temperature,
            top_p: defaults.top_p,
            top_k: defaults.top_k,
            min_p: defaults.min_p,
            repetition_penalty: defaults.repetition_penalty,
            max_new_tokens: defaults.max_new_tokens,
        }
    }
}

async fn write_symlink_safe_file(path: &Path, bytes: &[u8], context: &str) -> Result<()> {
    reject_if_symlink(path, context)?;
    tokio::fs::write(path, bytes)
        .await
        .map_err(|source| HubError::Io {
            path: path.to_path_buf(),
            source,
        })
}

/// Persists manifest, chat template, sampling defaults, and system prompt metadata extracted
/// during an `ollama://` pull into `dest_dir` so `flm run` / `flm chat` consume them directly (`L190.A`).
pub(crate) async fn persist_pulled_ollama_metadata(
    dest_dir: &Path,
    pulled: &PulledOllamaModel,
) -> Result<()> {
    let manifest_bytes =
        serde_json::to_vec_pretty(&pulled.manifest).map_err(|source| HubError::Json {
            context: "manifest_serialization".to_owned(),
            source,
        })?;
    write_symlink_safe_file(
        &dest_dir.join(FILE_LEGACY_MANIFEST_JSON),
        &manifest_bytes,
        "refusing to overwrite symlink manifest.json",
    )
    .await?;
    write_symlink_safe_file(
        &dest_dir.join(FILE_OLLAMA_MANIFEST_JSON),
        &manifest_bytes,
        "refusing to overwrite symlink ollama_manifest.json",
    )
    .await?;

    if let Some(ref template_md) = pulled.template_md {
        write_symlink_safe_file(
            &dest_dir.join(FILE_OLLAMA_TEMPLATE_MD),
            template_md.as_bytes(),
            "refusing to overwrite symlink chat_template.tmpl.md",
        )
        .await?;
    }
    if let Some(ref sampling) = pulled.sampling_defaults {
        let gen_cfg = PersistedOllamaGenerationConfig::from(sampling);
        let gen_bytes = serde_json::to_vec_pretty(&gen_cfg).map_err(|source| HubError::Json {
            context: "ollama_generation_config".to_owned(),
            source,
        })?;
        write_symlink_safe_file(
            &dest_dir.join(FILE_OLLAMA_GENERATION_CONFIG),
            &gen_bytes,
            "refusing to overwrite symlink generation_config.json",
        )
        .await?;
    }
    if let Some(ref system_prompt) = pulled.system_prompt {
        write_symlink_safe_file(
            &dest_dir.join(FILE_OLLAMA_SYSTEM_PROMPT),
            system_prompt.as_bytes(),
            "refusing to overwrite symlink system_prompt.txt",
        )
        .await?;
    }
    Ok(())
}

struct OllamaLayerProgressCtx<'a> {
    client: &'a HubClient,
    model_ref: &'a OllamaModelRef,
    dest_dir: &'a Path,
    blobs_dir: &'a Path,
    total_files: usize,
    total_bytes: u64,
    timer: &'a TransferTimer,
    verify_digest: bool,
}

async fn pull_single_ollama_layer(
    layer: OllamaLayerDescriptor,
    file_index: usize,
    completed_bytes: &mut u64,
    ctx: &OllamaLayerProgressCtx<'_>,
    pulled: &mut PulledOllamaModel,
    on_progress: &mut impl FnMut(HubDownloadProgress),
) -> Result<()> {
    let kind = layer.kind()?;
    let layer_label = format!("sha256-{}", layer.sha256_hex().to_ascii_lowercase());
    let base_done = *completed_bytes;
    let (start_bps, start_eta) = ctx.timer.compute_metrics(base_done, ctx.total_bytes);
    on_progress(HubDownloadProgress::Downloading {
        current_file: layer_label.clone(),
        file_index,
        total_files: ctx.total_files,
        done_bytes: base_done,
        total_bytes: ctx.total_bytes,
        bytes_per_s: start_bps,
        eta_secs: start_eta,
    });
    let fetch_opts = OllamaLayerFetchOptions {
        verify_digest: ctx.verify_digest,
        needs_in_memory_bytes: matches!(
            kind,
            OllamaLayerKind::Template | OllamaLayerKind::Params | OllamaLayerKind::System
        ),
    };
    let (blob_path, blob_bytes, was_cached, downloaded_len) = {
        let (progress_tx, mut progress_rx) = tokio::sync::mpsc::unbounded_channel::<u64>();
        let fetch_fut = fetch_or_load_ollama_layer_blob(
            ctx.client,
            ctx.model_ref,
            &layer,
            ctx.blobs_dir,
            fetch_opts,
            move |layer_done| {
                if let Err(err) = progress_tx.send(layer_done) {
                    tracing::trace!(error = %err, "Ollama layer progress receiver closed");
                }
            },
        );
        tokio::pin!(fetch_fut);
        let mut rx_open = true;
        loop {
            tokio::select! {
                biased;
                res = &mut fetch_fut => break res?,
                maybe_done = progress_rx.recv(), if rx_open => {
                    if let Some(layer_done) = maybe_done {
                        let done_bytes = base_done.saturating_add(layer_done);
                        let (bytes_per_s, eta_secs) =
                            ctx.timer.compute_metrics(done_bytes, ctx.total_bytes);
                        on_progress(HubDownloadProgress::Downloading {
                            current_file: layer_label.clone(),
                            file_index,
                            total_files: ctx.total_files,
                            done_bytes,
                            total_bytes: ctx.total_bytes,
                            bytes_per_s,
                            eta_secs,
                        });
                    } else {
                        rx_open = false;
                    }
                }
            }
        }
    };
    pulled.bytes_downloaded = pulled.bytes_downloaded.saturating_add(downloaded_len);
    *completed_bytes = base_done.saturating_add(layer.size.max(downloaded_len));
    let (end_bps, end_eta) = ctx.timer.compute_metrics(*completed_bytes, ctx.total_bytes);
    on_progress(HubDownloadProgress::Downloading {
        current_file: layer_label,
        file_index,
        total_files: ctx.total_files,
        done_bytes: *completed_bytes,
        total_bytes: ctx.total_bytes,
        bytes_per_s: end_bps,
        eta_secs: end_eta,
    });
    apply_ollama_layer_metadata(kind, ctx.dest_dir, &blob_path, &blob_bytes, pulled)?;
    pulled.layers.push(OllamaDownloadedLayer {
        kind,
        digest: layer.digest,
        size: layer.size,
        local_path: blob_path,
        was_cached,
    });
    Ok(())
}

pub(crate) async fn execute_ollama_pull_with_progress(
    client: &HubClient,
    uri: &ModelSourceUri,
    dest_dir: &Path,
    options: &OllamaPullOptions,
    on_progress: &mut impl FnMut(HubDownloadProgress),
) -> Result<PulledOllamaModel> {
    let model_ref = OllamaModelRef::from_uri(uri)?;
    let repo_label = format!(
        "{}/{}:{}",
        model_ref.namespace, model_ref.model, model_ref.tag
    );
    if options.cancel.is_cancelled() {
        return Err(HubError::Cancelled {
            repo: model_ref.model.clone(),
        });
    }
    on_progress(HubDownloadProgress::FetchingManifest { repo: repo_label });
    let manifest = fetch_ollama_manifest(client, &model_ref).await?;

    reject_if_symlink(
        dest_dir,
        "refusing to pull Ollama model into symlinked destination directory",
    )?;
    let blobs_dir = dest_dir.join("blobs");
    reject_if_symlink(
        &blobs_dir,
        "refusing to pull Ollama blobs into symlinked blobs directory",
    )?;
    tokio::fs::create_dir_all(&blobs_dir)
        .await
        .map_err(|source| HubError::Io {
            path: blobs_dir.clone(),
            source,
        })?;

    let total_files = manifest.layers.len();
    let total_bytes: u64 = manifest.layers.iter().map(|layer| layer.size).sum();
    let timer = TransferTimer::new(0);
    let ctx = OllamaLayerProgressCtx {
        client,
        model_ref: &model_ref,
        dest_dir,
        blobs_dir: &blobs_dir,
        total_files,
        total_bytes,
        timer: &timer,
        verify_digest: options.verify_digest,
    };
    let mut completed_bytes = 0u64;
    let mut pulled = PulledOllamaModel {
        manifest,
        model_path: None,
        template_md: None,
        sampling_defaults: None,
        system_prompt: None,
        projector_path: None,
        adapter_path: None,
        draft_path: None,
        layers: Vec::with_capacity(total_files),
        bytes_downloaded: 0,
    };

    for idx in 0..pulled.manifest.layers.len() {
        if options.cancel.is_cancelled() {
            return Err(HubError::Cancelled {
                repo: model_ref.model.clone(),
            });
        }
        let Some(layer) = pulled.manifest.layers.get(idx).cloned() else {
            break;
        };
        pull_single_ollama_layer(
            layer,
            idx.saturating_add(1),
            &mut completed_bytes,
            &ctx,
            &mut pulled,
            on_progress,
        )
        .await?;
    }

    persist_pulled_ollama_metadata(dest_dir, &pulled).await?;
    on_progress(HubDownloadProgress::Ready {
        path: dest_dir.to_path_buf(),
        bytes_on_disk: completed_bytes,
        files_count: pulled.layers.len(),
    });

    Ok(pulled)
}

fn apply_ollama_layer_metadata(
    kind: OllamaLayerKind,
    dest_dir: &Path,
    blob_path: &Path,
    bytes_ref: &[u8],
    pulled: &mut PulledOllamaModel,
) -> Result<()> {
    match kind {
        OllamaLayerKind::Model => {
            if pulled.model_path.is_none() {
                let materialized =
                    materialize_gguf_blob(blob_path, &dest_dir.join(FILE_OLLAMA_MODEL_GGUF))?;
                pulled.model_path = Some(materialized);
            }
        }
        OllamaLayerKind::Template => {
            let template_str = match std::str::from_utf8(bytes_ref) {
                Ok(s) => s,
                Err(err) => {
                    return Err(HubError::UnsupportedPlatform(format!(
                        "Ollama template layer is not valid UTF-8: {err}"
                    )));
                }
            };
            let md_tmpl =
                flm_tokenizer::chat_template::convert_ollama_go_template_to_md_tmpl(template_str)
                    .map_err(|err| {
                    HubError::UnsupportedPlatform(format!(
                        "failed converting Ollama Go template to md_tmpl: {err}"
                    ))
                })?;
            pulled.template_md = Some(md_tmpl);
        }
        OllamaLayerKind::Params => {
            pulled.sampling_defaults = Some(parse_ollama_params(bytes_ref)?);
        }
        OllamaLayerKind::System => {
            let prompt = match std::str::from_utf8(bytes_ref) {
                Ok(s) => s.to_owned(),
                Err(err) => {
                    return Err(HubError::UnsupportedPlatform(format!(
                        "Ollama system prompt is not valid UTF-8: {err}"
                    )));
                }
            };
            pulled.system_prompt = Some(prompt);
        }
        OllamaLayerKind::Projector => {
            if pulled.projector_path.is_none() {
                let materialized =
                    materialize_gguf_blob(blob_path, &dest_dir.join(FILE_OLLAMA_MMPROJ_GGUF))?;
                pulled.projector_path = Some(materialized);
            }
        }
        OllamaLayerKind::Adapter => {
            if pulled.adapter_path.is_none() {
                let materialized =
                    materialize_gguf_blob(blob_path, &dest_dir.join(FILE_OLLAMA_ADAPTER_GGUF))?;
                pulled.adapter_path = Some(materialized);
            }
        }
        OllamaLayerKind::Draft => {
            if pulled.draft_path.is_none() {
                let materialized =
                    materialize_gguf_blob(blob_path, &dest_dir.join(FILE_OLLAMA_DRAFT_GGUF))?;
                pulled.draft_path = Some(materialized);
            }
        }
        OllamaLayerKind::License
        | OllamaLayerKind::Messages
        | OllamaLayerKind::Prompt
        | OllamaLayerKind::Tools
        | OllamaLayerKind::Vision
        | OllamaLayerKind::Chunk
        | OllamaLayerKind::Config
        | OllamaLayerKind::Manifest => {}
    }
    Ok(())
}
