#![forbid(unsafe_code)]
//! LAN peer-to-peer shard cache download (`flm pull --peer-cache <URL>`) and `--ple-layers <CSV>`
//! selective filter helpers backed by [`flm_runtime::p2p_shard::P2pShardDownloader`].

use std::{
    collections::BTreeSet,
    io::Write,
    ops::Deref,
    path::{Path, PathBuf},
};

use clap::Args;
use flm_common::{Error, Result};
use flm_get::{
    ArtefactDigest, HubClient, HubError, HubSource, INITIAL_GGUF_HEADER_PROBE_BYTES,
    MAX_GGUF_HEADER_PROBE_BYTES, RangeRequestHeaders, RangeStatus, RepoTreeEntry, ShardLayerFilter,
    VerifiedFileRecord, VerifiedManifest, is_gguf_file, is_split_gguf_entry_set,
    is_strata_repo_tree, select_split_gguf_shards, validate_relative_path,
};
use flm_runtime::p2p_shard::{
    P2pPeerEndpoint, P2pShardDownloader, P2pShardError, P2pShardStats, validate_shard_filename,
};
use flm_safetensors::parse_gguf_tensor_names_from_prefix;

use super::{DownloadCliArgs, hub_error, resolve_cli_shard_filter};

const HEADER_RANGE_PREFIX: &str = "bytes=";
const DEFAULT_P2P_MODEL_SUBDIR: &str = "model";
const GGUF_PROBE_ALLOC_CAP_BYTES: usize = 256 * 1024;
const GGUF_PROBE_CAP_SENTINEL: &str = "p2p_gguf_header_probe_cap";
const HTTP_UNAUTHORIZED_STATUS: u16 = 401;
const OFFLINE_GGUF_PROBE_REASON: &str = "offline airplane mode is active";

/// Dedicated LAN `--peer-cache` bearer credential source (strictly isolated from Hugging Face
/// `--token` / `--token-env` so Hub tokens are never sent to LAN peers).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerCacheAuth<'a> {
    /// Name of an environment variable holding the LAN peer bearer token (`--peer-cache-token-env`).
    pub token_env: Option<&'a str>,
    /// Literal LAN peer bearer token (`--peer-cache-token`).
    pub token: Option<&'a str>,
}

/// Clap arguments for `flm pull` / `flm download`.
///
/// Extends [`DownloadCliArgs`] with `--ple-layers <CSV>`, `--peer-cache <URL>`, `--peer-cache-token`, and `--peer-cache-token-env`
/// while preserving `Deref<Target = DownloadCliArgs>`.
#[derive(Args, Debug, Clone)]
pub struct DownloadHubCliArgs {
    /// Standard repository, Hub discovery, and layer-range download options.
    #[command(flatten)]
    pub base: DownloadCliArgs,
    /// Comma-separated zero-based decoder layers hosting `per_layer_token_embd` (default: `1`).
    #[arg(long, value_name = "CSV")]
    pub ple_layers: Option<String>,
    /// LAN peer base URL serving `/v1/flm/shards/range` (8 MiB SHA-256 windows + Hub fallback).
    #[arg(long, value_name = "URL")]
    pub peer_cache: Option<String>,
    /// Name of an environment variable holding the bearer token for `--peer-cache` LAN peers.
    #[arg(long, value_name = "VAR", conflicts_with = "peer_cache_token")]
    pub peer_cache_token_env: Option<String>,
    /// Literal bearer token for `--peer-cache` LAN peers (prefer `--peer-cache-token-env`).
    #[arg(long, value_name = "TOKEN")]
    pub peer_cache_token: Option<String>,
}

impl Deref for DownloadHubCliArgs {
    type Target = DownloadCliArgs;

    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

/// Resolves `--layers`, `--shard-role`, and optional `--ple-layers <CSV>` into a validated
/// [`ShardLayerFilter`].
///
/// # Errors
/// Returns [`Error::Config`] if any range, role, or PLE CSV token is invalid.
pub fn resolve_cli_shard_filter_with_ple(
    layers: Option<&str>,
    shard_role: Option<&str>,
    ple_layers_csv: Option<&str>,
) -> Result<Option<ShardLayerFilter>> {
    let base = resolve_cli_shard_filter(layers, shard_role)?;
    let Some(raw_csv) = ple_layers_csv.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(base);
    };
    let parsed_ple =
        ShardLayerFilter::parse_ple_layers_csv(raw_csv).map_err(|err| hub_error(&err))?;
    match base {
        Some(filter) => Ok(Some(filter.with_ple_layers(parsed_ple))),
        None => Err(Error::Config(
            "`--ple-layers` requires `--layers <START..END>` (or `--shard-role coordinator`)"
                .to_owned(),
        )),
    }
}

/// Pulls a model repository preferring a LAN `--peer-cache <URL>` (`/v1/flm/shards/range`,
/// `<= 8 MiB` SHA-256-verified streaming windows) with automatic per-window fallback to Hugging
/// Face Hub (or configured `--mirror`) and full-artefact SHA-256 verification.
///
/// # Errors
/// Returns [`Error`] if peer URL validation, Hub manifest resolution, fallback transfer, or
/// cryptographic digest verification fails.
pub(super) async fn execute_peer_cache_pull_async(
    client: &HubClient,
    source: &HubSource,
    target_dir: &Path,
    requested_quant: Option<&str>,
    shard_filter: Option<ShardLayerFilter>,
    peer_cache_url: &str,
    peer_auth: PeerCacheAuth<'_>,
) -> Result<(PathBuf, P2pShardStats)> {
    let peer_url = peer_cache_url.trim();
    if peer_url.is_empty() {
        return Err(Error::Config(
            "`--peer-cache` URL cannot be empty".to_owned(),
        ));
    }
    let raw_entries = client
        .fetch_manifest(source)
        .await
        .map_err(|err| hub_error(&err))?;
    let entries =
        select_entries_for_peer_pull(client, source, &raw_entries, requested_quant, shard_filter)
            .await?;
    std::fs::create_dir_all(target_dir).map_err(Error::Io)?;

    let model_subdir = target_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && !s.starts_with('.'))
        .unwrap_or(DEFAULT_P2P_MODEL_SUBDIR)
        .to_owned();
    let peer_bearer = resolve_optional_peer_token(peer_auth)?;
    let peer_endpoint = P2pPeerEndpoint::new(peer_url.to_owned(), peer_bearer);

    let mut aggregate_stats = P2pShardStats::default();
    let mut verified_records = std::collections::BTreeMap::new();

    for entry in &entries {
        let dest_path = target_dir.join(&entry.path);
        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent).map_err(Error::Io)?;
        }
        let digest = entry.artefact_digest().map_err(|err| hub_error(&err))?;
        let is_p2p_shard = match validate_shard_filename(&entry.path, false) {
            Ok(_) => true,
            Err(_companion) => false,
        };

        if is_p2p_shard && entry.effective_size() > 0 {
            let file_stats = download_single_shard_p2p_or_hub(
                client,
                source,
                entry,
                &model_subdir,
                &dest_path,
                peer_endpoint.clone(),
            )
            .await?;
            aggregate_stats.windows_fetched = aggregate_stats
                .windows_fetched
                .saturating_add(file_stats.windows_fetched);
            aggregate_stats.bytes_from_peers = aggregate_stats
                .bytes_from_peers
                .saturating_add(file_stats.bytes_from_peers);
            aggregate_stats.fallback_ranges = aggregate_stats
                .fallback_ranges
                .saturating_add(file_stats.fallback_ranges);
            let sha_hex =
                verify_file_sha256_streaming(&dest_path, &digest, entry.effective_size())?;
            verified_records.insert(
                entry.path.clone(),
                VerifiedFileRecord {
                    size: entry.effective_size(),
                    sha256: matches!(digest, ArtefactDigest::Sha256(_)).then_some(sha_hex),
                    digest: Some(digest),
                },
            );
        } else {
            let bytes = client
                .resolve(source, &entry.path)
                .await
                .map_err(|err| hub_error(&err))?;
            let actual_sha = flm_get::compute_sha256_hex(&bytes);
            if let ArtefactDigest::Sha256(ref expected) = digest
                && !actual_sha.eq_ignore_ascii_case(expected)
            {
                return Err(Error::Config(format!(
                    "SHA-256 mismatch for `{}`: expected {expected}, got {actual_sha}",
                    entry.path
                )));
            }
            std::fs::write(&dest_path, &bytes).map_err(Error::Io)?;
            verified_records.insert(
                entry.path.clone(),
                VerifiedFileRecord {
                    size: bytes.len() as u64,
                    sha256: Some(actual_sha),
                    digest: Some(digest),
                },
            );
        }
    }

    let manifest = VerifiedManifest {
        files: verified_records,
        ..VerifiedManifest::default()
    };
    let manifest_json = serde_json::to_vec_pretty(&manifest)
        .map_err(|err| Error::Config(format!("failed encoding verified manifest: {err}")))?;
    std::fs::write(target_dir.join(VerifiedManifest::FILE_NAME), manifest_json)
        .map_err(Error::Io)?;

    Ok((target_dir.to_path_buf(), aggregate_stats))
}

fn resolve_hub_file_url(client: &HubClient, source: &HubSource, rel_path: &str) -> String {
    match client.config().endpoint_override {
        Some(ref base) => format!(
            "{}/{}/resolve/{}/{}",
            base.trim_end_matches('/'),
            source.repo_id,
            source.revision,
            rel_path
        ),
        None => source
            .provider
            .resolve_file_url(&source.repo_id, &source.revision, rel_path),
    }
}

fn gguf_probe_eof_reached(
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
    source: &HubSource,
    url: &str,
    target_u64: u64,
) -> std::result::Result<(Vec<u8>, bool, Option<RangeStatus>, Option<u64>), HubError> {
    let target_len = usize::try_from(target_u64).map_err(|err| HubError::InvalidManifest {
        reason: format!("GGUF header probe window {target_u64} exceeds usize: {err}"),
    })?;
    let end_incl = target_u64.saturating_sub(1);
    let req = RangeRequestHeaders {
        start_offset: 0,
        range: Some(format!("{HEADER_RANGE_PREFIX}0-{end_incl}")),
        if_range: None,
    };
    let token = client.config().hub_token_for_url(url);
    let mut buf = Vec::with_capacity(target_len.min(GGUF_PROBE_ALLOC_CAP_BYTES));
    let mut stopped_at_cap = false;
    let outcome = client
        .transport()
        .get_range_streaming(url, &req, token.as_ref(), &mut |chunk| {
            let remaining = target_len.saturating_sub(buf.len());
            if remaining == 0 {
                stopped_at_cap = true;
                return Err(HubError::Cancelled {
                    repo: GGUF_PROBE_CAP_SENTINEL.to_owned(),
                });
            }
            if chunk.len() > remaining {
                if let Some(head) = chunk.get(..remaining) {
                    buf.extend_from_slice(head);
                }
                stopped_at_cap = true;
                return Err(HubError::Cancelled {
                    repo: GGUF_PROBE_CAP_SENTINEL.to_owned(),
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
                repo: source.repo_id.to_string(),
            })
        }
        Err(err) => Err(err),
    }
}

async fn probe_gguf_shard_tensor_names(
    client: &HubClient,
    source: &HubSource,
    entry: &RepoTreeEntry,
) -> Result<Vec<String>> {
    validate_relative_path(&entry.path).map_err(|err| hub_error(&err))?;
    let url = resolve_hub_file_url(client, source, &entry.path);
    if client.config().offline {
        return Err(hub_error(&HubError::Offline {
            url,
            reason: OFFLINE_GGUF_PROBE_REASON.to_owned(),
        }));
    }
    let known_size = entry.effective_size();
    let mut window = INITIAL_GGUF_HEADER_PROBE_BYTES;
    loop {
        let target_u64 = if known_size > 0 {
            window.min(known_size)
        } else {
            window
        };
        if target_u64 == 0 {
            return Err(Error::Config(format!(
                "split GGUF shard '{}' is empty (0 bytes)",
                entry.path
            )));
        }
        let (buf, stopped_at_cap, status, cr_total) =
            fetch_gguf_header_prefix_window(client, source, &url, target_u64)
                .await
                .map_err(|err| hub_error(&err))?;
        match parse_gguf_tensor_names_from_prefix(&buf) {
            Ok(Some(names)) => return Ok(names),
            Err(err) => {
                return Err(Error::Config(format!(
                    "corrupt GGUF header in split shard '{}': {err}",
                    entry.path
                )));
            }
            Ok(None) => {
                if gguf_probe_eof_reached(
                    known_size,
                    target_u64,
                    buf.len() as u64,
                    stopped_at_cap,
                    status,
                    cr_total,
                ) {
                    return Err(Error::Config(format!(
                        "split GGUF shard '{}' ended at {} bytes before completing GGUF tensor directory",
                        entry.path,
                        buf.len()
                    )));
                }
                if window >= MAX_GGUF_HEADER_PROBE_BYTES {
                    return Err(Error::Config(format!(
                        "split GGUF shard '{}' header exceeds {MAX_GGUF_HEADER_PROBE_BYTES} byte Range probe ceiling",
                        entry.path
                    )));
                }
                window = window.saturating_mul(2).min(MAX_GGUF_HEADER_PROBE_BYTES);
            }
        }
    }
}

async fn filter_split_gguf_for_peer_pull(
    client: &HubClient,
    source: &HubSource,
    model_files: &[RepoTreeEntry],
    filter: ShardLayerFilter,
) -> Result<Vec<RepoTreeEntry>> {
    filter.validate().map_err(|err| hub_error(&err))?;
    let mut probed = Vec::with_capacity(model_files.len());
    for entry in model_files {
        let names = probe_gguf_shard_tensor_names(client, source, entry).await?;
        probed.push((entry.path.clone(), names));
    }
    let kept_paths = select_split_gguf_shards(&probed, filter).map_err(|err| hub_error(&err))?;
    let kept_set: BTreeSet<&str> = kept_paths.iter().map(String::as_str).collect();
    let mut selected = Vec::with_capacity(kept_paths.len());
    for path in &kept_paths {
        if kept_set.contains(path.as_str())
            && let Some(found) = model_files.iter().find(|entry| &entry.path == path)
        {
            selected.push(found.clone());
        }
    }
    Ok(selected)
}

async fn select_entries_for_peer_pull(
    client: &HubClient,
    source: &HubSource,
    raw_entries: &[RepoTreeEntry],
    requested_quant: Option<&str>,
    shard_filter: Option<ShardLayerFilter>,
) -> Result<Vec<RepoTreeEntry>> {
    let Some(filter) = shard_filter else {
        return Ok(raw_entries.to_vec());
    };
    if raw_entries
        .iter()
        .any(|e| e.path == flm_safetensors::FILE_SAFETENSORS_INDEX)
    {
        let idx_bytes = client
            .resolve(source, flm_safetensors::FILE_SAFETENSORS_INDEX)
            .await
            .map_err(|err| hub_error(&err))?;
        let idx_str = std::str::from_utf8(&idx_bytes).map_err(|err| {
            Error::Config(format!(
                "{} is not valid UTF-8: {err}",
                flm_safetensors::FILE_SAFETENSORS_INDEX
            ))
        })?;
        return flm_get::filter_repo_entries_for_shard(raw_entries, idx_str, filter)
            .map_err(|err| hub_error(&err));
    }
    let has_gguf = raw_entries.iter().any(|e| is_gguf_file(&e.path));
    if !is_strata_repo_tree(raw_entries) && (requested_quant.is_some() || has_gguf) {
        let mut selected = flm_get::hub::select_gguf_candidates_or_default(
            raw_entries,
            &source.repo_id,
            requested_quant,
        )
        .map_err(|err| hub_error(&err))?;
        if !filter.includes_embed() {
            selected.mmproj_file = None;
        }
        if is_split_gguf_entry_set(&selected.model_files) {
            selected.model_files =
                filter_split_gguf_for_peer_pull(client, source, &selected.model_files, filter)
                    .await?;
        }
        return Ok(flm_get::hub::collect_gguf_repo_download_entries(
            raw_entries,
            &selected,
        ));
    }
    Ok(raw_entries.to_vec())
}

fn resolve_optional_peer_token(auth: PeerCacheAuth<'_>) -> Result<Option<String>> {
    if let (Some(tok), Some(var)) = (
        auth.token.map(str::trim).filter(|s| !s.is_empty()),
        auth.token_env.map(str::trim).filter(|s| !s.is_empty()),
    ) {
        tracing::debug!(
            token_len = tok.len(),
            env_var = var,
            "Conflicting peer cache token flags"
        );
        return Err(Error::Config(
            "`--peer-cache-token` and `--peer-cache-token-env` are mutually exclusive".to_owned(),
        ));
    }
    if let Some(tok) = auth.token.map(str::trim).filter(|s| !s.is_empty()) {
        tracing::warn!(
            "--peer-cache-token exposes the peer token through the process argument list; prefer --peer-cache-token-env"
        );
        return Ok(Some(tok.to_owned()));
    }
    if let Some(var) = auth.token_env.map(str::trim).filter(|s| !s.is_empty()) {
        let val = std::env::var(var).map_err(|err| {
            Error::Config(format!(
                "failed reading --peer-cache-token-env variable `{var}`: {err}"
            ))
        })?;
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_owned()));
        }
    }
    Ok(None)
}

async fn download_single_shard_p2p_or_hub(
    client: &HubClient,
    source: &HubSource,
    entry: &RepoTreeEntry,
    model_subdir: &str,
    dest_path: &Path,
    peer: P2pPeerEndpoint,
) -> Result<P2pShardStats> {
    let file_url = resolve_hub_file_url(client, source, &entry.path);
    let hub_token = client
        .config()
        .hub_token_for_url(&file_url)
        .map(|t| t.as_str().to_owned());
    let subdir = model_subdir.to_owned();
    let file_name = entry.path.clone();
    let total_size = entry.effective_size();
    let dest = dest_path.to_path_buf();

    tokio::task::spawn_blocking(move || -> Result<P2pShardStats> {
        let downloader = P2pShardDownloader::new(vec![peer])
            .map_err(|err| Error::Config(format!("P2P shard client init failed: {err}")))?;
        let mut fb_builder = reqwest::blocking::Client::builder()
            .tcp_nodelay(true)
            .connect_timeout(std::time::Duration::from_secs(30))
            .timeout(std::time::Duration::from_secs(300));
        if file_url.starts_with("http://127.0.0.1")
            || file_url.starts_with("http://localhost")
            || file_url.starts_with("http://[::1]")
        {
            fb_builder = fb_builder.no_proxy();
        }
        let fallback_http = fb_builder
            .build()
            .map_err(|err| Error::Config(format!("Hub fallback HTTP client init failed: {err}")))?;
        downloader
            .download_file_with_fallback(
                &subdir,
                &file_name,
                Some(total_size),
                &dest,
                |start, len, writer: &mut dyn Write| {
                    let end_incl = start.saturating_add(len).saturating_sub(1);
                    let range_hdr = format!("{HEADER_RANGE_PREFIX}{start}-{end_incl}");
                    let mut req = fallback_http
                        .get(&file_url)
                        .header(reqwest::header::RANGE, range_hdr);
                    if let Some(ref tok) = hub_token {
                        req = req.bearer_auth(tok);
                    }
                    let mut resp = req
                        .send()
                        .map_err(|err| P2pShardError::Fallback(err.to_string()))?;
                    let status = resp.status();
                    if status != reqwest::StatusCode::PARTIAL_CONTENT
                        && !(status == reqwest::StatusCode::OK && start == 0 && len == total_size)
                    {
                        return Err(P2pShardError::Fallback(format!(
                            "upstream Hub returned HTTP {} for '{file_name}' range {start}..{}",
                            status.as_u16(),
                            start.saturating_add(len)
                        )));
                    }
                    let copied = std::io::copy(&mut resp, writer)?;
                    if copied != len {
                        return Err(P2pShardError::Fallback(format!(
                            "upstream Hub range truncated for '{file_name}': expected {len} B, got {copied} B"
                        )));
                    }
                    Ok(())
                },
            )
            .map_err(|err| Error::Config(format!("P2P shard download failed for `{file_name}`: {err}")))
    })
    .await
    .map_err(|err| Error::Config(format!("P2P shard download worker aborted: {err}")))?
}

fn verify_file_sha256_streaming(
    path: &Path,
    expected: &ArtefactDigest,
    total_bytes: u64,
) -> Result<String> {
    use std::io::Read as _;

    let mut file = std::fs::File::open(path).map_err(Error::Io)?;
    let mut verifier = flm_get::StreamDigestVerifier::new(expected, total_bytes);
    let mut buf = vec![0_u8; flm_runtime::p2p_shard::P2P_SHARD_STREAM_CHUNK_BYTES];
    loop {
        let read = file.read(&mut buf).map_err(Error::Io)?;
        if read == 0 {
            break;
        }
        if let Some(slice) = buf.get(..read) {
            verifier.update(slice);
        }
    }
    let path_str = path.display().to_string();
    match verifier.finalize(&path_str) {
        Ok(actual_hex) => Ok(actual_hex),
        Err(err) => {
            if let Err(rm_err) = std::fs::remove_file(path) {
                tracing::debug!(error = %rm_err, path = %path_str, "Failed removing digest-mismatched shard");
            }
            Err(hub_error(&err))
        }
    }
}
