//! CLI subcommand for downloading models from Hugging Face or compatible hub providers.

mod discovery;
pub mod p2p;
mod strata_slice;

use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use clap::Args;
pub use discovery::{
    format_hub_discovery_table, format_hub_discovery_table_with_budget, run_search,
};
use flm_common::Result;
use flm_get::{
    ArtefactDigest, DownloadCancel, HubClient, HubClientConfig, HubDownloadProgress, HubError,
    HubSource, HubToken, PullOptions, ShardLayerFilter, ShardRole,
    bundle_ingest::{BundleIngestReceipt, StreamingBundleIngestor},
};
pub use p2p::{DownloadHubCliArgs, PeerCacheAuth, resolve_cli_shard_filter_with_ple};

const COORDINATOR_ZERO_RANGE: &str = "0..0";
const SHARD_ROLE_WORKER: &str = "worker";
const SHARD_ROLE_HEAD: &str = "head";
const SHARD_ROLE_COORDINATOR: &str = "coordinator";
const SHARD_ROLE_COORDINATOR_SNAKE: &str = "coordinator_only";
const SHARD_ROLE_COORDINATOR_KEBAB: &str = "coordinator-only";

/// Default result limit for `flm download` discovery mode (`L98.B.1`).
pub const DEFAULT_CLI_DISCOVERY_LIMIT: usize = 10;

/// Minimum interval between terminal progress line updates to avoid flooding output.
const PROGRESS_THROTTLE_MS: u64 = 250;

/// Error text returned when the transfer was stopped through [`cancel_download`].
const DOWNLOAD_CANCELLED_MESSAGE: &str = "Model download cancelled";

/// CLI arguments for `flm download` supporting both direct repository acquisition and
/// dynamic Hugging Face Hub `/api/models` discovery (`--search`, `--size 4b`, `--trending`) (`L98.B.1`).
#[derive(Args, Debug, Clone)]
pub struct DownloadCliArgs {
    /// Repository identifier (`owner/repo`), URL (`https://huggingface.co/owner/repo/tree/main`), or alias (`edge0-35b`).
    ///
    /// Optional when discovery flags (`--search`, `--size`, `--sort`, or `--trending`) are provided.
    pub source: Option<String>,
    /// Free-text search substring on Hugging Face Hub (`/api/models?search=...`).
    #[arg(long, value_name = "QUERY")]
    pub search: Option<String>,
    /// Parameter count size filter (`<1b`, `1b-3b`, `4b`, `8b`, `10b-20b`, `20b+`, or range `1b..8b` / `<=4b`).
    #[arg(long, value_name = "BUCKET")]
    pub size: Option<String>,
    /// Modality filter (`all`, `multimodal`, `vision`, `audio`, `video`, `omni`, `text-only`, `reasoning`, `tools`) (`L115.A.2`).
    #[arg(long, value_name = "MODALITY")]
    pub modality: Option<String>,
    /// Sort order for Hub discovery (`optimal`, `trending`, `latest`, `updated`, `downloads`, `likes`, `smallest`, `largest`).
    #[arg(long, value_name = "ORDER")]
    pub sort: Option<String>,
    /// Optional single-device or cluster RAM budget for `optimal` ranking & fit (e.g. `40.8G`, `71.4G`).
    #[arg(long, value_name = "SPEC")]
    pub ram_budget: Option<String>,
    /// Number of cluster/swarm nodes contributing to `--ram-budget` (`1` for single device).
    #[arg(
        long,
        default_value_t = flm_get::DEFAULT_CLUSTER_NODE_COUNT,
        value_name = "N"
    )]
    pub cluster_nodes: u16,
    /// Sort discovery results by Hugging Face `trendingScore` descending (shortcut for `--sort trending`).
    #[arg(long)]
    pub trending: bool,
    /// Sort discovery results by newest release date descending (shortcut for `--sort latest`).
    #[arg(long, conflicts_with = "trending")]
    pub latest: bool,
    /// Maximum number of models to return in discovery mode (default: `10`).
    #[arg(long, default_value_t = DEFAULT_CLI_DISCOVERY_LIMIT, value_name = "N")]
    pub limit: usize,
    /// Automatically download the #1 matching model after discovery.
    #[arg(long)]
    pub install_first: bool,
    /// Stream-transpose `SEPARATE` MoE checkpoints into 16 KiB-aligned `EXPERT_BUNDLE_PACKED` layout (`1.00x` disk space, `L103.A.1`).
    #[arg(long)]
    pub stream_transpose: bool,
    /// Base directory where models are stored (default: `models`).
    #[arg(long, default_value = "models")]
    pub models_dir: PathBuf,
    /// Optional explicit folder name inside `models_dir`.
    #[arg(long)]
    pub folder: Option<String>,
    /// Optional git revision override.
    #[arg(long)]
    pub revision: Option<String>,
    /// Name of an environment variable holding the hub access token (`--token-env`).
    #[arg(long, value_name = "VAR", conflicts_with = "token")]
    pub token_env: Option<String>,
    /// Hub access token passed literally (`--token`).
    #[arg(long, value_name = "TOKEN")]
    pub token: Option<String>,
    /// Base URL of a Hugging Face compatible mirror (`--mirror`).
    #[arg(long, visible_alias = "endpoint", value_name = "URL")]
    pub mirror: Option<String>,
    /// Selective decoder layer-range slice (`START..END`, or `0..0` for a thin coordinator head).
    ///
    /// Downloads only companion metadata/tokenizer files plus the exact `.safetensors` shards
    /// containing the assigned layers.
    #[arg(long, value_name = "START..END")]
    pub layers: Option<String>,
    /// Distributed node role for `--layers` (`worker`, `head`, or `coordinator`; defaults to `worker`).
    #[arg(long, value_name = "ROLE")]
    pub shard_role: Option<String>,
}

impl DownloadCliArgs {
    /// Returns `true` if discovery flags (`--search`, `--size`, `--modality`, `--sort`, or `--trending`) are active.
    #[must_use]
    pub const fn has_discovery_flags(&self) -> bool {
        self.search.is_some()
            || self.size.is_some()
            || self.modality.is_some()
            || self.sort.is_some()
            || self.ram_budget.is_some()
            || self.cluster_nodes > flm_get::DEFAULT_CLUSTER_NODE_COUNT
            || self.trending
            || self.latest
    }
}

/// Options and arguments for `flm download`.
#[derive(Debug, Clone)]
pub struct DownloadArgs<'a> {
    /// Repository identifier (`owner/repo`), URL (`https://huggingface.co/owner/repo/tree/main`), or alias (`edge0-35b`).
    pub source: &'a str,
    /// Base directory where models are stored (`./models` by default).
    pub models_dir: &'a Path,
    /// Optional explicit folder name inside `models_dir`.
    pub folder: Option<&'a str>,
    /// Optional git revision override.
    pub revision: Option<&'a str>,
    /// Whether to format progress and final result as JSON.
    pub json_output: bool,
    /// Name of an environment variable holding the hub Bearer token (`--token-env`, `L84.D.2`).
    pub token_env: Option<&'a str>,
    /// Literal hub Bearer token (`--token`); insecure because argv is visible to other processes
    /// and shell history (`L84.D.2`).
    pub token: Option<&'a str>,
    /// Absolute `http(s)` base URL of a Hugging Face compatible mirror (`--mirror`, `L84.D.2`).
    pub mirror: Option<&'a str>,
    /// Whether to stream-transpose `SEPARATE` MoE `.safetensors` files into `EXPERT_BUNDLE_PACKED` during download (`L180.F`).
    pub stream_transpose: bool,
    /// Optional selective decoder layer-range slice (`START..END`, or `0..0` for `coordinator`).
    pub layers: Option<&'a str>,
    /// Optional selective shard role (`worker`, `head`, or `coordinator`).
    pub shard_role: Option<&'a str>,
    /// Optional comma-separated zero-based PLE layers (`--ple-layers`, default `1`).
    pub ple_layers: Option<&'a str>,
    /// Optional LAN peer base URL serving `/v1/flm/shards/range` (`--peer-cache`).
    pub peer_cache: Option<&'a str>,
}

/// Resolves `--layers <START..END>` and `--shard-role <worker|head|coordinator>` into an optional
/// validated [`ShardLayerFilter`] for selective partial-disk checkpoint pulls.
///
/// Defaults `--shard-role` to [`ShardRole::Worker`] when `--layers` is non-empty, and
/// automatically maps `--layers 0..0` (with omitted or `coordinator` role) and standalone
/// `--shard-role coordinator` to [`ShardLayerFilter::coordinator_only`].
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the role token or range bounds are invalid.
pub fn resolve_cli_shard_filter(
    layers: Option<&str>,
    shard_role: Option<&str>,
) -> Result<Option<ShardLayerFilter>> {
    let parsed_role = match shard_role.map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            SHARD_ROLE_WORKER => Some(ShardRole::Worker),
            SHARD_ROLE_HEAD => Some(ShardRole::Head),
            SHARD_ROLE_COORDINATOR
            | SHARD_ROLE_COORDINATOR_SNAKE
            | SHARD_ROLE_COORDINATOR_KEBAB => Some(ShardRole::CoordinatorOnly),
            other => {
                return Err(flm_common::Error::Config(format!(
                    "invalid `--shard-role` value '{other}': expected `{SHARD_ROLE_WORKER}`, `{SHARD_ROLE_HEAD}`, or `{SHARD_ROLE_COORDINATOR}`"
                )));
            }
        },
    };
    let clean_layers = layers.map(str::trim).filter(|s| !s.is_empty());
    match (clean_layers, parsed_role) {
        (None, None) => Ok(None),
        (None, Some(ShardRole::CoordinatorOnly)) => Ok(Some(ShardLayerFilter::coordinator_only())),
        (None, Some(role)) => Err(flm_common::Error::Config(format!(
            "`--shard-role {role}` requires `--layers <START..END>`"
        ))),
        (Some(COORDINATOR_ZERO_RANGE), None | Some(ShardRole::CoordinatorOnly)) => {
            Ok(Some(ShardLayerFilter::coordinator_only()))
        }
        (Some(spec), maybe_role) => {
            let role = maybe_role.unwrap_or(ShardRole::Worker);
            ShardLayerFilter::parse_spec(spec, role)
                .map(Some)
                .map_err(|e| hub_error(&e))
        }
    }
}

const HTTP_PREFIX: &str = "http://";
const HTTPS_PREFIX: &str = "https://";
const OLLAMA_PREFIX: &str = "ollama://";
const SAFETENSORS_SUFFIX: &str = ".safetensors";
const HEADER_CHECKSUM_SHA256: &str = "x-checksum-sha256";
const HEADER_LINKED_ETAG: &str = "x-linked-etag";
const RANGE_PROBE_FIRST_BYTE: &str = "bytes=0-0";
const WEAK_ETAG_PREFIX: &str = "W/";
const SHA256_URI_PREFIX: &str = "sha256:";
const CONTENT_RANGE_SLASH: char = '/';
const QUERY_SEPARATOR: char = '?';
const PATH_SEPARATOR: char = '/';
const QUOTE_CHAR: char = '"';
const SHA256_HEX_LEN: usize = 64;

pub(super) fn is_direct_safetensors_http_url(source: &str) -> bool {
    if !(source.starts_with(HTTP_PREFIX) || source.starts_with(HTTPS_PREFIX)) {
        return false;
    }
    let without_query = source.split(QUERY_SEPARATOR).next().unwrap_or(source);
    without_query.ends_with(SAFETENSORS_SUFFIX)
}

fn extract_sha256_header_value(headers: &reqwest::header::HeaderMap) -> Option<String> {
    for candidate in [
        headers.get(HEADER_CHECKSUM_SHA256),
        headers.get(HEADER_LINKED_ETAG),
        headers.get(reqwest::header::ETAG),
    ] {
        let Some(val) = candidate else {
            continue;
        };
        let raw = match val.to_str() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "ignoring non-UTF-8 digest header");
                continue;
            }
        };
        let cleaned = raw
            .trim()
            .trim_start_matches(WEAK_ETAG_PREFIX)
            .trim_matches(QUOTE_CHAR)
            .trim_start_matches(SHA256_URI_PREFIX);
        if cleaned.len() == SHA256_HEX_LEN && cleaned.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(cleaned.to_ascii_lowercase());
        }
    }
    None
}

fn parse_content_range_total_bytes(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let hdr = headers.get(reqwest::header::CONTENT_RANGE)?;
    let raw = match hdr.to_str() {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "ignoring non-UTF-8 Content-Range header");
            return None;
        }
    };
    let (_, total_str) = raw.rsplit_once(CONTENT_RANGE_SLASH)?;
    match total_str.trim().parse::<u64>() {
        Ok(total) => Some(total),
        Err(err) => {
            tracing::debug!(error = %err, total_str, "invalid Content-Range total byte count");
            None
        }
    }
}

async fn execute_direct_url_stream_transpose(
    client: &HubClient,
    args: &DownloadArgs<'_>,
    folder_override: Option<&str>,
) -> Result<PathBuf> {
    flm_serve::ensure_rustls_crypto_provider();
    let probe_client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| {
            flm_common::Error::Config(format!("stream-transpose HTTP client init failed: {e}"))
        })?;
    let probe_resp = probe_client
        .get(args.source)
        .header(reqwest::header::RANGE, RANGE_PROBE_FIRST_BYTE)
        .send()
        .await
        .map_err(|e| {
            flm_common::Error::Config(format!("stream-transpose URL probe failed: {e}"))
        })?;
    if !probe_resp.status().is_success()
        && probe_resp.status() != reqwest::StatusCode::PARTIAL_CONTENT
    {
        return Err(flm_common::Error::Config(format!(
            "stream-transpose URL probe returned HTTP {} for {}",
            probe_resp.status(),
            args.source
        )));
    }
    let total_bytes = parse_content_range_total_bytes(probe_resp.headers())
        .or_else(|| {
            (probe_resp.status() == reqwest::StatusCode::OK)
                .then(|| probe_resp.content_length())
                .flatten()
        })
        .ok_or_else(|| {
            flm_common::Error::Config(format!(
                "stream-transpose URL {} did not advertise total byte length via Content-Range",
                args.source
            ))
        })?;
    let expected_sha256 = extract_sha256_header_value(probe_resp.headers()).ok_or_else(|| {
        flm_common::Error::Config(format!(
            "stream-transpose URL {} missing 64-hex SHA-256 header (`x-checksum-sha256`, `x-linked-etag`, or `etag`)",
            args.source
        ))
    })?;
    drop(probe_resp);

    let target_dir = match folder_override {
        Some(folder) => args.models_dir.join(folder),
        None => args.models_dir.to_path_buf(),
    };
    tokio::fs::create_dir_all(&target_dir)
        .await
        .map_err(flm_common::Error::Io)?;
    let file_name = args
        .source
        .split(QUERY_SEPARATOR)
        .next()
        .unwrap_or(args.source)
        .rsplit(PATH_SEPARATOR)
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(flm_safetensors::FILE_MODEL_SAFETENSORS);
    let dest_path = target_dir.join(file_name);
    let mut ingestor = StreamingBundleIngestor::new(&dest_path, total_bytes, expected_sha256);
    let receipt = ingestor
        .download_and_transpose_url(client, args.source)
        .await
        .map_err(|e| hub_error(&e))?;
    if !args.json_output {
        crate::out_println!(
            "Stream-transposed {} ({} network bytes -> {} packed bytes)",
            dest_path.display(),
            receipt.network_bytes_ingested,
            receipt.packed_file_bytes
        );
    }
    Ok(dest_path)
}

/// Execute a direct HTTP `.safetensors` streaming transpose using [`StreamingBundleIngestor`] (`L103.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if network ingestion or digest verification fails.
pub fn run_stream_transpose_url(
    url: &str,
    dest_path: &Path,
    expected_total_bytes: u64,
    expected_sha256: &str,
) -> Result<BundleIngestReceipt> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;
    rt.block_on(async {
        let client = HubClient::new();
        let mut ingestor =
            StreamingBundleIngestor::new(dest_path, expected_total_bytes, expected_sha256);
        ingestor
            .download_and_transpose_url(&client, url)
            .await
            .map_err(|e| hub_error(&e))
    })
}

/// Executes `flm pull` / `flm download` with parsed `--ple-layers`, `--peer-cache`, and isolated
/// `--peer-cache-token` / `--peer-cache-token-env` flags (no `std::env::args()` scraping).
///
/// # Errors
/// Returns [`flm_common::Error`] if arguments are missing, Hub discovery fails, or repository download fails.
pub fn run_download_hub_cli(
    cli_args: &DownloadHubCliArgs,
    json_output: bool,
) -> Result<Option<PathBuf>> {
    let base = &cli_args.base;
    if base.has_discovery_flags() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(flm_common::Error::Io)?;
        return rt.block_on(async { discovery::execute_discovery_async(base, json_output).await });
    }
    let source = base
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            flm_common::Error::Config(
                "missing <SOURCE> or discovery flags (`--search <QUERY>`, `--size 4b --trending`)"
                    .to_owned(),
            )
        })?;
    let dl_args = DownloadArgs {
        source,
        models_dir: &base.models_dir,
        folder: base.folder.as_deref(),
        revision: base.revision.as_deref(),
        json_output,
        token_env: base.token_env.as_deref(),
        token: base.token.as_deref(),
        mirror: base.mirror.as_deref(),
        stream_transpose: base.stream_transpose,
        layers: base.layers.as_deref(),
        shard_role: base.shard_role.as_deref(),
        ple_layers: cli_args.ple_layers.as_deref(),
        peer_cache: cli_args.peer_cache.as_deref(),
    };
    if base.stream_transpose {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(flm_common::Error::Io)?;
        let transposed_dir =
            rt.block_on(async { execute_stream_transpose_download_async(&dl_args).await })?;
        return Ok(Some(transposed_dir));
    }
    let peer_auth = PeerCacheAuth {
        token_env: cli_args.peer_cache_token_env.as_deref(),
        token: cli_args.peer_cache_token.as_deref(),
    };
    Ok(Some(run_download_with_peer_auth(&dl_args, peer_auth)?))
}

/// Executes `flm pull` / `flm download` CLI flags (`--search`, `--size`, `--layers`, or `<SOURCE>`).
///
/// # Errors
/// Returns [`flm_common::Error`] if arguments are missing, Hub discovery fails, or repository download fails.
pub fn run_download_cli(cli_args: &DownloadCliArgs, json_output: bool) -> Result<Option<PathBuf>> {
    let hub_args = DownloadHubCliArgs {
        base: cli_args.clone(),
        ple_layers: None,
        peer_cache: None,
        peer_cache_token_env: None,
        peer_cache_token: None,
    };
    run_download_hub_cli(&hub_args, json_output)
}

/// Executes the `download` subcommand using `tokio` runtime without LAN `--peer-cache` bearer auth.
///
/// # Errors
/// Returns [`flm_common::Error`] if source parsing, network transfer, or verification fails.
pub fn run_download(args: &DownloadArgs<'_>) -> Result<PathBuf> {
    run_download_with_peer_auth(args, PeerCacheAuth::default())
}

/// Executes the `download` subcommand using `tokio` runtime with explicit isolated [`PeerCacheAuth`].
///
/// # Errors
/// Returns [`flm_common::Error`] if source parsing, network transfer, or verification fails.
pub fn run_download_with_peer_auth(
    args: &DownloadArgs<'_>,
    peer_auth: PeerCacheAuth<'_>,
) -> Result<PathBuf> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;

    rt.block_on(async { execute_download_with_peer_auth_async(args, peer_auth).await })
}

/// Cancels an in-flight model download matching `source_or_id` (or `"*"` for all active downloads) (`L80.H.7`).
///
/// Emits [`flm_chat::OperationStage::Cancelled`] for [`flm_chat::OperationKind::Download`] and
/// returns `true` if an active download was cancelled.
#[must_use]
pub fn cancel_download(source_or_id: &str) -> bool {
    let cancelled = flm_chat::models::cancel_registered_download(source_or_id);
    flm_chat::models::record_global_operation_progress(flm_chat::OperationProgress::new(
        flm_chat::OperationKind::Download,
        0,
        0,
        flm_chat::OperationStage::Cancelled,
    ));
    cancelled
}

pub(super) fn validate_folder_override(folder: &str) -> Result<&str> {
    let trimmed = folder.trim();
    if trimmed.is_empty() || trimmed.contains('\\') {
        return Err(flm_common::Error::Config(format!(
            "invalid --folder override `{folder}`: must be a relative path inside models_dir"
        )));
    }
    for comp in Path::new(trimmed).components() {
        if matches!(
            comp,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        ) {
            return Err(flm_common::Error::Config(format!(
                "invalid --folder override `{folder}`: path traversal or absolute path is not allowed"
            )));
        }
    }
    Ok(trimmed)
}

async fn execute_ollama_download_async(
    client: &HubClient,
    args: &DownloadArgs<'_>,
    folder_override: Option<&str>,
) -> Result<PathBuf> {
    let uri = flm_get::ModelSourceUri::parse(args.source)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let model_ref = flm_get::OllamaModelRef::from_uri(&uri)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let target_dir = match folder_override {
        Some(f) => args.models_dir.join(f),
        None => args.models_dir.join(model_ref.local_dir_name()),
    };
    if !args.json_output {
        crate::out_println!(
            "Pulling Ollama model {} into {}...",
            args.source,
            target_dir.display()
        );
    }
    let cancel = DownloadCancel::from_watch(flm_chat::models::register_download_cancellation(
        args.source,
    ));
    let opts = flm_get::OllamaPullOptions::default().with_cancel(cancel);
    let mut last_print = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    let mut last_file_idx = 0usize;
    let outcome = flm_get::ollama::pull_ollama_model_with_progress(
        client,
        &uri,
        &target_dir,
        &opts,
        |progress| {
            if args.json_output {
                match serde_json::to_string(&progress) {
                    Ok(line) => crate::out_println!("{line}"),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed serializing Ollama progress JSON");
                    }
                }
                return;
            }
            format_terminal_progress(&progress, &mut last_print, &mut last_file_idx);
        },
    )
    .await;
    flm_chat::models::unregister_download_cancellation(args.source);
    let pulled = outcome.map_err(|err| {
        if err.is_cancelled() {
            flm_common::Error::Config(DOWNLOAD_CANCELLED_MESSAGE.to_owned())
        } else {
            hub_error(&err)
        }
    })?;
    if !args.json_output {
        crate::out_println!(
            "Successfully pulled {} layers ({} bytes downloaded) into {}",
            pulled.layers.len(),
            pulled.bytes_downloaded,
            target_dir.display()
        );
        if let Some(ref model_path) = pulled.model_path {
            crate::out_println!("  model: {}", model_path.display());
        }
        if let Some(ref projector_path) = pulled.projector_path {
            crate::out_println!("  mmproj: {}", projector_path.display());
        }
        if let Some(ref draft_path) = pulled.draft_path {
            crate::out_println!("  draft: {}", draft_path.display());
        }
    }
    Ok(target_dir)
}

const EXT_SAFETENSORS: &str = "safetensors";

fn resolve_repo_target_dir(
    args: &DownloadArgs<'_>,
    source: &HubSource,
    folder_override: Option<&str>,
) -> PathBuf {
    match folder_override {
        Some(folder) => args.models_dir.join(folder),
        None => args.models_dir.join(source.repo_id.folder_name()),
    }
}

async fn execute_stream_transpose_download_async(args: &DownloadArgs<'_>) -> Result<PathBuf> {
    if args.source.starts_with(OLLAMA_PREFIX) {
        let client = build_hub_client(args)?;
        let folder_override = match args.folder {
            Some(f) => Some(validate_folder_override(f)?),
            None => None,
        };
        return execute_ollama_download_async(&client, args, folder_override).await;
    }

    let client = build_hub_client(args)?;
    let is_short_alias = !args.source.contains('/') && !args.source.contains(':');
    let folder_name_alias = match args.source.to_ascii_lowercase().as_str() {
        "edge0-32b" | "32b" | "edge032b" => Some(flm_get::constants::SHORT_ALIAS_35B),
        _ => None,
    };
    let folder_override = match args
        .folder
        .or(folder_name_alias)
        .or_else(|| is_short_alias.then_some(args.source))
    {
        Some(f) => Some(validate_folder_override(f)?),
        None => None,
    };
    if is_direct_safetensors_http_url(args.source) {
        return execute_direct_url_stream_transpose(&client, args, folder_override).await;
    }
    let source = HubSource::parse(args.source)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?
        .with_revision_override(args.revision)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let shard_filter =
        resolve_cli_shard_filter_with_ple(args.layers, args.shard_role, args.ple_layers)?;
    let raw_entries = client
        .fetch_manifest(&source)
        .await
        .map_err(|e| hub_error(&e))?;
    let entries = if let Some(filter) = shard_filter
        && raw_entries
            .iter()
            .any(|entry| entry.path == flm_safetensors::FILE_SAFETENSORS_INDEX)
    {
        let index_bytes = client
            .resolve(&source, flm_safetensors::FILE_SAFETENSORS_INDEX)
            .await
            .map_err(|e| hub_error(&e))?;
        let index_json = std::str::from_utf8(&index_bytes).map_err(|e| {
            flm_common::Error::Config(format!(
                "{} is not valid UTF-8: {e}",
                flm_safetensors::FILE_SAFETENSORS_INDEX
            ))
        })?;
        flm_get::shard_filter::filter_repo_entries_for_shard(&raw_entries, index_json, filter)
            .map_err(|e| hub_error(&e))?
    } else {
        raw_entries
    };
    let target_dir = resolve_repo_target_dir(args, &source, folder_override);
    std::fs::create_dir_all(&target_dir).map_err(flm_common::Error::Io)?;

    let mut transposed_shards = 0usize;
    let mut passthrough_shards = 0usize;
    for entry in &entries {
        let dest_path = target_dir.join(&entry.path);
        if let Some(parent) = dest_path.parent() {
            std::fs::create_dir_all(parent).map_err(flm_common::Error::Io)?;
        }
        let is_safetensors = Path::new(&entry.path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS));
        let digest = entry.artefact_digest().map_err(|e| hub_error(&e))?;
        if is_safetensors && let ArtefactDigest::Sha256(ref sha256) = digest {
            let file_url =
                source
                    .provider
                    .resolve_file_url(&source.repo_id, &source.revision, &entry.path);
            let mut ingestor = StreamingBundleIngestor::new(&dest_path, entry.size, sha256);
            match ingestor
                .download_and_transpose_url(&client, &file_url)
                .await
            {
                Ok(receipt) => {
                    transposed_shards = transposed_shards.saturating_add(1);
                    tracing::info!(
                        file = %entry.path,
                        ingested_bytes = receipt.network_bytes_ingested,
                        packed_bytes = receipt.packed_file_bytes,
                        "Stream-transposed MoE shard via StreamingBundleIngestor"
                    );
                    continue;
                }
                Err(HubError::ChecksumMismatch { .. } | HubError::AuthRequired { .. }) => {
                    return Err(flm_common::Error::Config(format!(
                        "stream-transpose failed integrity/auth verification for `{}`",
                        entry.path
                    )));
                }
                Err(err) => {
                    ingestor.remove_cursor();
                    if dest_path.is_file()
                        && let Err(rm_err) = std::fs::remove_file(&dest_path)
                    {
                        tracing::debug!(error = %rm_err, path = %dest_path.display(), "Failed removing non-MoE partial dest before passthrough download");
                    }
                    tracing::info!(
                        file = %entry.path,
                        reason = %err,
                        "Shard is not a SEPARATE MoE bundle; downloading verified raw artefact"
                    );
                    passthrough_shards = passthrough_shards.saturating_add(1);
                }
            }
        }
        let raw_bytes = client
            .resolve(&source, &entry.path)
            .await
            .map_err(|e| hub_error(&e))?;
        if let ArtefactDigest::Sha256(ref expected_sha256) = digest {
            let actual_sha256 = flm_get::compute_sha256_hex(&raw_bytes);
            if !actual_sha256.eq_ignore_ascii_case(expected_sha256) {
                return Err(flm_common::Error::Config(format!(
                    "SHA-256 mismatch for `{}`: expected {expected_sha256}, got {actual_sha256}",
                    entry.path
                )));
            }
        }
        std::fs::write(&dest_path, &raw_bytes).map_err(flm_common::Error::Io)?;
    }

    if !args.json_output {
        crate::out_println!(
            "Downloaded {} into {} (stream-transposed shards: {transposed_shards}, passthrough shards: {passthrough_shards})",
            source.repo_id,
            target_dir.display()
        );
    }
    if target_dir.file_name().and_then(|s| s.to_str()) == Some(flm_get::constants::SHORT_ALIAS_35B)
    {
        create_alias_link_or_marker(args.models_dir);
    }
    Ok(target_dir)
}

async fn execute_download_async(args: &DownloadArgs<'_>) -> Result<PathBuf> {
    execute_download_with_peer_auth_async(args, PeerCacheAuth::default()).await
}

async fn execute_download_with_peer_auth_async(
    args: &DownloadArgs<'_>,
    peer_auth: PeerCacheAuth<'_>,
) -> Result<PathBuf> {
    let shard_filter =
        resolve_cli_shard_filter_with_ple(args.layers, args.shard_role, args.ple_layers)?;
    if let Some(filter) = shard_filter
        && let Some(sliced_dir) = strata_slice::try_slice_strata_pack_async(args, filter).await?
    {
        return Ok(sliced_dir);
    }

    let client = build_hub_client(args)?;

    let is_short_alias = !args.source.contains('/') && !args.source.contains(':');
    let folder_name_alias = match args.source.to_ascii_lowercase().as_str() {
        "edge0-32b" | "32b" | "edge032b" => Some(flm_get::constants::SHORT_ALIAS_35B),
        _ => None,
    };
    let folder_override = match args
        .folder
        .or(folder_name_alias)
        .or_else(|| is_short_alias.then_some(args.source))
    {
        Some(f) => Some(validate_folder_override(f)?),
        None => None,
    };

    if args.source.starts_with(OLLAMA_PREFIX) {
        return execute_ollama_download_async(&client, args, folder_override).await;
    }

    if args.stream_transpose && is_direct_safetensors_http_url(args.source) {
        return execute_direct_url_stream_transpose(&client, args, folder_override).await;
    }

    let (parsed_source, requested_quant) = flm_get::hub::split_hf_source_and_quant(args.source)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let source = parsed_source
        .with_revision_override(args.revision)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    if !args.json_output {
        if let Some(filter) = shard_filter {
            crate::out_println!(
                "Downloading {} (revision: {}, shard layers: {}..{} [{}]) into {}...",
                source.repo_id,
                source.revision,
                filter.start,
                filter.end,
                filter.role,
                args.models_dir.display()
            );
        } else {
            crate::out_println!(
                "Downloading {} (revision: {}) into {}...",
                source.repo_id,
                source.revision,
                args.models_dir.display()
            );
        }
    }

    if let Some(peer_cache_url) = args.peer_cache.map(str::trim).filter(|s| !s.is_empty()) {
        let target_dir = resolve_repo_target_dir(args, &source, folder_override);
        let (downloaded_dir, stats) = p2p::execute_peer_cache_pull_async(
            &client,
            &source,
            &target_dir,
            requested_quant.as_deref(),
            shard_filter,
            peer_cache_url,
            peer_auth,
        )
        .await?;
        if !args.json_output {
            crate::out_println!(
                "Downloaded {} into {} (peer cache: {} windows / {} B, Hub fallback ranges: {})",
                source.repo_id,
                downloaded_dir.display(),
                stats.windows_fetched,
                stats.bytes_from_peers,
                stats.fallback_ranges
            );
        }
        return Ok(downloaded_dir);
    }

    let cancel = DownloadCancel::from_watch(flm_chat::models::register_download_cancellation(
        args.source,
    ));
    let mut last_print = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(Instant::now);
    let mut last_file_idx = 0usize;
    let pull_opts = PullOptions {
        requested_quant,
        folder_override: folder_override.map(str::to_owned),
        shard_filter,
    };

    let outcome = client
        .pull_with_cancel(&source, &pull_opts, args.models_dir, cancel, |progress| {
            if args.json_output {
                match serde_json::to_string(&progress) {
                    Ok(line) => crate::out_println!("{line}"),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed serializing progress JSON");
                    }
                }
                return;
            }
            format_terminal_progress(&progress, &mut last_print, &mut last_file_idx);
        })
        .await;
    flm_chat::models::unregister_download_cancellation(args.source);
    let (downloaded_dir, selected_gguf) = outcome.map_err(|err| {
        if err.is_cancelled() {
            flm_common::Error::Config(DOWNLOAD_CANCELLED_MESSAGE.to_owned())
        } else {
            hub_error(&err)
        }
    })?;
    if let Some(selected) = selected_gguf
        && !args.json_output
    {
        crate::out_println!("{}", flm_get::hub::format_selected_gguf_summary(&selected));
    }

    if downloaded_dir.file_name().and_then(|s| s.to_str())
        == Some(flm_get::constants::SHORT_ALIAS_35B)
    {
        create_alias_link_or_marker(args.models_dir);
    }

    Ok(downloaded_dir)
}

/// Builds the hub client for one `flm download` invocation (`L84.D.2`).
///
/// Precedence: CLI flags → `[hub]` section of the discovered `agent.toml` → `HF_TOKEN` /
/// `HUGGING_FACE_HUB_TOKEN` / `HF_ENDPOINT` environment.
fn build_hub_client(args: &DownloadArgs<'_>) -> Result<HubClient> {
    let workdir = std::env::current_dir().map_err(flm_common::Error::Io)?;
    let loaded = flm_config::ConfigLoader::new()
        .with_workdir(&workdir)
        .load()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let mut config = HubClientConfig::from_flm_config(&loaded.config).map_err(|e| hub_error(&e))?;
    if let Some(var_name) = args.token_env {
        config = config
            .with_token_from_env(var_name)
            .map_err(|e| hub_error(&e))?;
    }
    if let Some(token) = args.token {
        tracing::warn!(
            "--token exposes the hub token through the process argument list; prefer --token-env"
        );
        config = config.with_hub_token(Some(HubToken::new(token)));
    }
    if let Some(mirror) = args.mirror {
        config = config.with_endpoint(mirror).map_err(|e| hub_error(&e))?;
    }
    config = config.with_stream_transpose(args.stream_transpose);
    Ok(HubClient::with_config(config))
}

/// Maps a hub client error onto the CLI's configuration error (the message is user facing).
fn hub_error(err: &HubError) -> flm_common::Error {
    flm_common::Error::Config(err.to_string())
}

const FILE_ALIAS_MARKER: &str = ".flm_alias";

/// Creates the `edge0-32b` -> `edge0-35b` alias directory link or marker inside `models_dir`.
///
/// On Unix, creates a relative symbolic link `edge0-32b -> edge0-35b`.
/// On Windows, attempts `std::os::windows::fs::symlink_dir` first, then an NTFS directory
/// junction (`cmd /C mklink /J`), and if unprivileged Developer Mode symlink/junction creation
/// fails, writes `edge0-32b/.flm_alias` pointing to `edge0-35b` so [`crate::backend::resolve_model_dir`]
/// resolves `edge0-32b` cleanly across all platforms.
pub fn create_alias_link_or_marker(models_dir: &Path) {
    let alias_link = models_dir.join(flm_get::constants::SHORT_ALIAS_32B);
    if alias_link.exists() {
        return;
    }

    #[cfg(unix)]
    {
        if let Err(e) = std::os::unix::fs::symlink(flm_get::constants::SHORT_ALIAS_35B, &alias_link)
        {
            tracing::debug!(
                error = %e,
                "Could not create edge0-32b Unix symlink; writing .flm_alias marker"
            );
            write_alias_marker(&alias_link, flm_get::constants::SHORT_ALIAS_35B);
        }
    }

    #[cfg(windows)]
    {
        if let Err(e) =
            std::os::windows::fs::symlink_dir(flm_get::constants::SHORT_ALIAS_35B, &alias_link)
        {
            tracing::debug!(
                error = %e,
                "Windows symlink_dir unavailable; attempting junction or .flm_alias marker"
            );
            let target_dir = models_dir.join(flm_get::constants::SHORT_ALIAS_35B);
            let junction_ok = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &alias_link.to_string_lossy(),
                    &target_dir.to_string_lossy(),
                ])
                .output()
                .is_ok_and(|out| out.status.success());
            if !junction_ok {
                write_alias_marker(&alias_link, flm_get::constants::SHORT_ALIAS_35B);
            }
        }
    }
}

fn write_alias_marker(alias_dir: &Path, target_folder: &str) {
    if let Err(e) = std::fs::create_dir_all(alias_dir) {
        tracing::warn!(error = %e, "Failed to create alias directory {}", alias_dir.display());
        return;
    }
    let marker = alias_dir.join(FILE_ALIAS_MARKER);
    if let Err(e) = std::fs::write(&marker, format!("{target_folder}\n")) {
        tracing::warn!(error = %e, "Failed to write alias marker {}", marker.display());
    }
}

#[must_use]
/// Formats a [`HubDownloadProgress`] event into a DEC Mode 2026 synchronized terminal redraw buffer (`L106.H.2`).
///
/// Uses the canonical Rust-layer `HubDownloadProgress::format_cli_line` from `flm-get`.
pub fn format_download_progress_redraw(progress: &HubDownloadProgress) -> String {
    let line = progress.format_cli_line();
    crate::repl_editor::format_synchronized_redraw(&line)
}

fn format_terminal_progress(
    progress: &HubDownloadProgress,
    last_print: &mut Instant,
    last_file_idx: &mut usize,
) {
    if !progress.is_unthrottled_milestone() {
        match progress {
            HubDownloadProgress::Downloading {
                file_index,
                done_bytes,
                total_bytes,
                ..
            } => {
                let now = Instant::now();
                let file_changed = *file_index != *last_file_idx;
                let completed = *done_bytes >= *total_bytes && *total_bytes > 0;
                if !file_changed
                    && !completed
                    && now.duration_since(*last_print) < Duration::from_millis(PROGRESS_THROTTLE_MS)
                {
                    return;
                }
                *last_print = now;
                *last_file_idx = *file_index;
            }
            HubDownloadProgress::Verifying {
                bytes_done,
                bytes_total,
                ..
            } => {
                let now = Instant::now();
                if *bytes_done < *bytes_total
                    && now.duration_since(*last_print) < Duration::from_millis(PROGRESS_THROTTLE_MS)
                {
                    return;
                }
                *last_print = now;
            }
            _ => {}
        }
    }
    let sync_frame = format_download_progress_redraw(progress);
    crate::out_println!("{sync_frame}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_download_progress_redraw_resuming_and_retrying() {
        let resume = HubDownloadProgress::Resuming {
            current_file: "model.safetensors".to_owned(),
            file_index: 1,
            total_files: 2,
            resumed_file_bytes: 50 * 1024 * 1024,
            file_total_bytes: 100 * 1024 * 1024,
            done_bytes: 50 * 1024 * 1024,
            total_bytes: 100 * 1024 * 1024,
        };
        let frame_resume = format_download_progress_redraw(&resume);
        assert!(frame_resume.starts_with("\x1b[?2026h"));
        assert!(frame_resume.ends_with("\x1b[?2026l"));
        assert!(
            frame_resume.contains("↻ [flm-get · Resume 1/2] Continuing [1/2] model.safetensors from 50.00 / 100.00 MiB (50.0% on disk)..."),
            "unexpected resume redraw: {frame_resume}"
        );

        let retry = HubDownloadProgress::Retrying {
            current_file: "model.safetensors".to_owned(),
            attempt: 2,
            max_retries: 4,
            next_retry_in_ms: 800,
            resume_offset: 50 * 1024 * 1024,
            done_bytes: 50 * 1024 * 1024,
            total_bytes: 100 * 1024 * 1024,
            reason: "HTTP 503 Service Unavailable".to_owned(),
        };
        let frame_retry = format_download_progress_redraw(&retry);
        assert!(
            frame_retry.contains("⚠ [flm-get · Retry 2/4]"),
            "unexpected retry redraw: {frame_retry}"
        );
        assert!(
            frame_retry.contains("HTTP 503 Service Unavailable"),
            "unexpected retry redraw: {frame_retry}"
        );
    }

    #[test]
    fn test_truncate_column_caps_long_repo_ids_cleanly() {
        let short = "Edge0/Edge0-8B-A1B-preview";
        assert_eq!(discovery::truncate_column(short, 60), short);
        let long = "a".repeat(80);
        let capped = discovery::truncate_column(&long, 60);
        assert_eq!(capped.chars().count(), 60);
        assert!(capped.ends_with('…'));
    }

    #[test]
    fn test_resolve_cli_shard_filter_defaults_worker_and_supports_coordinator() {
        assert_eq!(
            resolve_cli_shard_filter(None, None).expect("empty filter"),
            None
        );
        assert_eq!(
            resolve_cli_shard_filter(Some("12..15"), None).expect("default worker"),
            Some(ShardLayerFilter::worker(12, 15).expect("valid worker range"))
        );
        assert_eq!(
            resolve_cli_shard_filter(Some("0..3"), Some("head")).expect("explicit head"),
            Some(ShardLayerFilter::head(0, 3).expect("valid head range"))
        );
        assert_eq!(
            resolve_cli_shard_filter(Some("0..0"), None).expect("auto coordinator 0..0"),
            Some(ShardLayerFilter::coordinator_only())
        );
        assert_eq!(
            resolve_cli_shard_filter(Some("0..0"), Some("coordinator"))
                .expect("explicit coordinator"),
            Some(ShardLayerFilter::coordinator_only())
        );
        assert_eq!(
            resolve_cli_shard_filter(None, Some("coordinator")).expect("coordinator without range"),
            Some(ShardLayerFilter::coordinator_only())
        );
        assert!(
            resolve_cli_shard_filter(None, Some("worker")).is_err(),
            "worker role without --layers must fail loudly"
        );
        assert!(
            resolve_cli_shard_filter(Some("4..4"), Some("worker")).is_err(),
            "empty worker range must fail loudly"
        );
    }
}
