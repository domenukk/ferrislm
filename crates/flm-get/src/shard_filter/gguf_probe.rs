#![forbid(unsafe_code)]
//! Bounded HTTP `Range` header probing for selective split-GGUF shard filtering.

use std::collections::BTreeSet;

use flm_safetensors::parse_gguf_tensor_names_from_prefix;

use super::{
    INITIAL_GGUF_HEADER_PROBE_BYTES, MAX_GGUF_HEADER_PROBE_BYTES, ShardLayerFilter,
    select_split_gguf_shards,
};
use crate::{
    bridge::{RangeRequestHeaders, RangeStatus},
    cancel::DownloadCancel,
    client::HubClient,
    error::{HubError, Result},
    types::{HubSource, RepoTreeEntry, validate_relative_path},
};

const INITIAL_PROBE_ALLOC_CAP_BYTES: usize = 256 * 1024;
const HTTP_UNAUTHORIZED_STATUS: u16 = 401;
const OFFLINE_PROBE_REASON: &str = "offline airplane mode is active";
const PROBE_CAP_SENTINEL: &str = "gguf_header_probe_cap";

fn probe_eof_reached(
    known_size: u64,
    target_u64: u64,
    got_u64: u64,
    stopped_at_cap: bool,
    status: Option<RangeStatus>,
    content_range_total: Option<u64>,
) -> bool {
    if known_size > 0 {
        return got_u64 >= known_size || (!stopped_at_cap && got_u64 < target_u64);
    }
    match status {
        Some(RangeStatus::Ok200) => !stopped_at_cap,
        Some(RangeStatus::RangeNotSatisfiable416) => true,
        Some(RangeStatus::PartialContent206) => {
            content_range_total.is_some_and(|tot| tot > target_u64 && got_u64 >= tot)
                || (!stopped_at_cap && got_u64 < target_u64)
        }
        None => !stopped_at_cap && got_u64 < target_u64,
    }
}

async fn fetch_gguf_header_prefix_window(
    client: &HubClient,
    effective_source: &HubSource,
    url: &str,
    target_u64: u64,
) -> Result<(Vec<u8>, bool, Option<RangeStatus>, Option<u64>)> {
    let target_len = usize::try_from(target_u64).map_err(|err| HubError::InvalidManifest {
        reason: format!("GGUF header probe window {target_u64} exceeds usize: {err}"),
    })?;
    let end_inclusive = target_u64.saturating_sub(1);
    let req = RangeRequestHeaders {
        start_offset: 0,
        range: Some(format!("bytes=0-{end_inclusive}")),
        if_range: None,
    };
    let token = client.config().hub_token_for_url(url);
    let mut buf = Vec::with_capacity(target_len.min(INITIAL_PROBE_ALLOC_CAP_BYTES));
    let mut stopped_at_cap = false;
    let outcome = client
        .transport()
        .get_range_streaming(url, &req, token.as_ref(), &mut |chunk| {
            let remaining = target_len.saturating_sub(buf.len());
            if remaining == 0 {
                stopped_at_cap = true;
                return Err(HubError::Cancelled {
                    repo: PROBE_CAP_SENTINEL.to_owned(),
                });
            }
            if chunk.len() > remaining {
                if let Some(head) = chunk.get(..remaining) {
                    buf.extend_from_slice(head);
                }
                stopped_at_cap = true;
                return Err(HubError::Cancelled {
                    repo: PROBE_CAP_SENTINEL.to_owned(),
                });
            }
            buf.extend_from_slice(chunk);
            Ok(())
        })
        .await;

    match outcome {
        Ok(meta) => Ok((
            buf,
            stopped_at_cap,
            Some(meta.status),
            meta.content_range_total,
        )),
        Err(HubError::Cancelled { .. }) if stopped_at_cap => Ok((buf, true, None, None)),
        Err(HubError::Http { status, .. }) if status == HTTP_UNAUTHORIZED_STATUS => {
            Err(HubError::AuthRequired {
                repo: effective_source.repo_id.to_string(),
            })
        }
        Err(err) => Err(err),
    }
}

async fn probe_gguf_shard_tensor_names(
    client: &HubClient,
    effective_source: &HubSource,
    entry: &RepoTreeEntry,
    cancel: &DownloadCancel,
) -> Result<Vec<String>> {
    validate_relative_path(&entry.path)?;
    let url = effective_source.provider.resolve_file_url(
        &effective_source.repo_id,
        &effective_source.revision,
        &entry.path,
    );
    if client.config().offline {
        return Err(HubError::Offline {
            url,
            reason: OFFLINE_PROBE_REASON.to_owned(),
        });
    }

    let known_size = entry.effective_size();
    let mut window = INITIAL_GGUF_HEADER_PROBE_BYTES;
    loop {
        if cancel.is_cancelled() {
            return Err(if cancel.is_paused() {
                HubError::Paused {
                    repo: effective_source.repo_id.to_string(),
                }
            } else {
                HubError::Cancelled {
                    repo: effective_source.repo_id.to_string(),
                }
            });
        }
        let target_u64 = if known_size > 0 {
            window.min(known_size)
        } else {
            window
        };
        if target_u64 == 0 {
            return Err(HubError::InvalidManifest {
                reason: format!("split GGUF shard '{}' is empty (0 bytes)", entry.path),
            });
        }
        let (buf, stopped_at_cap, status, cr_total) =
            fetch_gguf_header_prefix_window(client, effective_source, &url, target_u64).await?;

        match parse_gguf_tensor_names_from_prefix(&buf) {
            Ok(Some(names)) => return Ok(names),
            Err(err) => {
                return Err(HubError::InvalidManifest {
                    reason: format!("corrupt GGUF header in split shard '{}': {err}", entry.path),
                });
            }
            Ok(None) => {
                let got_u64 = buf.len() as u64;
                if probe_eof_reached(
                    known_size,
                    target_u64,
                    got_u64,
                    stopped_at_cap,
                    status,
                    cr_total,
                ) {
                    return Err(HubError::InvalidManifest {
                        reason: format!(
                            "split GGUF shard '{}' ended at {} bytes before completing GGUF tensor directory",
                            entry.path,
                            buf.len()
                        ),
                    });
                }
                if window >= MAX_GGUF_HEADER_PROBE_BYTES {
                    return Err(HubError::InvalidManifest {
                        reason: format!(
                            "split GGUF shard '{}' header exceeds {MAX_GGUF_HEADER_PROBE_BYTES} byte Range probe ceiling",
                            entry.path
                        ),
                    });
                }
                window = window.saturating_mul(2).min(MAX_GGUF_HEADER_PROBE_BYTES);
            }
        }
    }
}

/// Probe split `.gguf` shard headers via bounded HTTP `Range: bytes=0-<end>` requests
/// (`256 KiB` doubling to `16 MiB`) and retain only shard `00001` plus shards holding tensors
/// required by `filter`.
pub(crate) async fn filter_split_gguf_entries_via_range(
    client: &HubClient,
    effective_source: &HubSource,
    model_files: &[RepoTreeEntry],
    filter: ShardLayerFilter,
    cancel: &DownloadCancel,
) -> Result<Vec<RepoTreeEntry>> {
    filter.validate()?;
    let mut probed = Vec::with_capacity(model_files.len());
    for entry in model_files {
        let names = probe_gguf_shard_tensor_names(client, effective_source, entry, cancel).await?;
        probed.push((entry.path.clone(), names));
    }
    let kept_paths = select_split_gguf_shards(&probed, filter)?;
    let kept_set: BTreeSet<&str> = kept_paths.iter().map(String::as_str).collect();
    let mut selected = Vec::with_capacity(kept_paths.len());
    for path in &kept_paths {
        if kept_set.contains(path.as_str())
            && let Some(found) = model_files.iter().find(|entry| &entry.path == path)
        {
            selected.push(found.clone());
        }
    }
    tracing::info!(
        repo = %effective_source.repo_id,
        role = %filter.role,
        layer_start = filter.start,
        layer_end = filter.end,
        selected_gguf_shards = selected.len(),
        total_gguf_shards = model_files.len(),
        "pulling selective layer-range split GGUF shard subset"
    );
    Ok(selected)
}
