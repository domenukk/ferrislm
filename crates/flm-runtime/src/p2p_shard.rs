//! Flow-controlled LAN peer-to-peer model shard inventory and byte-range download client.
//!
//! Enforces strict `<= 8 MiB` (`P2P_SHARD_MAX_WINDOW_BYTES`) per-window flow control, `64 KiB`
//! (`P2P_SHARD_STREAM_CHUNK_BYTES`) streaming I/O, private-LAN-only peer admission by default,
//! path-confinement and shard-extension allowlists, per-window SHA-256 verification, atomic
//! `.part` file commits, and seamless fallback to healthy peers or upstream origin.

use std::{
    net::{IpAddr, Ipv4Addr},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Authenticated route exposing a peer's confined model shard inventory.
pub const SHARD_INVENTORY_PATH: &str = "/v1/flm/shards/inventory";

/// Authenticated route streaming a bounded byte range of a confined model shard file.
pub const SHARD_RANGE_PATH: &str = "/v1/flm/shards/range";

/// Maximum byte span allowed in a single P2P shard range window (`8 MiB`).
pub const P2P_SHARD_MAX_WINDOW_BYTES: u64 = 8 * 1024 * 1024;

/// Streaming disk and socket read/write chunk size (`64 KiB`) bounding peak RAM per transfer.
pub const P2P_SHARD_STREAM_CHUNK_BYTES: usize = 65_536;

/// Minimum battery percentage required on an unplugged mobile device to serve P2P shard bytes.
pub const P2P_SHARD_MIN_UNPLUGGED_BATTERY_PERCENT: u8 = 30;

/// Response header reporting the complete byte length of the served shard file.
pub const HEADER_SHARD_TOTAL_SIZE: &str = "x-flm-shard-total-size";

/// Response header carrying the lowercase hex SHA-256 digest of the streamed `[start, end)` range.
pub const HEADER_RANGE_SHA256: &str = "x-flm-range-sha256";

/// Allowed exact safetensors shard-index manifest filename on `GET /v1/flm/shards/range`.
pub const MODEL_SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";

/// File extensions allowed for P2P model shard inventory and byte-range serving.
pub const ALLOWED_SHARD_EXTENSIONS: [&str; 3] = ["safetensors", "gguf", "strata"];

const PART_FILE_SUFFIX: &str = ".part";
const HOST_LOCALHOST: &str = "localhost";
const HEX_LOWER: [u8; 16] = *b"0123456789abcdef";

/// Descriptor for a single model shard file advertised by `GET /v1/flm/shards/inventory`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardFileDescriptor {
    /// Basename of the shard file inside the model directory (e.g. `"model-00001.safetensors"`).
    pub name: String,
    /// Exact file size on disk in bytes.
    pub size_bytes: u64,
}

/// Typed JSON payload returned by `GET /v1/flm/shards/inventory`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardInventoryResponse {
    /// Whether P2P shard serving is currently enabled and permitted by device power guardrails.
    pub serving_enabled: bool,
    /// Sorted shard files directly inside the requested confined model directory.
    pub files: Vec<ShardFileDescriptor>,
}

/// Summary counters returned after a flow-controlled P2P shard or range download completes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct P2pShardStats {
    /// Number of `<= 8 MiB` SHA-256-verified windows fetched from LAN peers.
    pub windows_fetched: u64,
    /// Total verified payload bytes received from LAN peers.
    pub bytes_from_peers: u64,
    /// Number of byte ranges fulfilled by the caller's upstream fallback closure.
    pub fallback_ranges: u64,
}

/// Connection coordinates for a candidate LAN peer serving `/v1/flm/shards/*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pPeerEndpoint {
    /// Base `http://` or `https://` URL of the peer (e.g. `"http://192.168.1.20:8080"`).
    pub base_url: String,
    /// Optional Bearer credential presented to the peer's authentication middleware.
    pub bearer_token: Option<String>,
}

impl P2pPeerEndpoint {
    /// Creates a new peer endpoint with optional bearer credential.
    #[must_use]
    pub fn new(base_url: impl Into<String>, bearer_token: Option<String>) -> Self {
        Self {
            base_url: base_url.into(),
            bearer_token,
        }
    }
}

/// Strongly-typed error across P2P shard path validation, transport, integrity, and disk commits.
#[derive(Debug, Error)]
pub enum P2pShardError {
    /// Rejected model subdirectory or shard filename.
    #[error("invalid shard path parameter '{param}': {reason}")]
    InvalidPath {
        /// Parameter name (`"model"` or `"file"`).
        param: &'static str,
        /// Validation diagnostic.
        reason: String,
    },
    /// Invalid byte range or flow-control window configuration.
    #[error("invalid shard byte range: {0}")]
    InvalidRange(String),
    /// Invalid or disallowed peer URL.
    #[error("invalid shard peer URL '{url}': {reason}")]
    InvalidPeerUrl {
        /// Offending peer URL.
        url: String,
        /// Diagnostic detail.
        reason: String,
    },
    /// Network or HTTP failure talking to a shard peer.
    #[error("shard peer '{url}' request failed: {reason}")]
    Transport {
        /// Peer endpoint URL.
        url: String,
        /// Failure reason.
        reason: String,
    },
    /// Byte-count or SHA-256 digest mismatch on a received shard window.
    #[error("shard integrity check failed from '{url}': {reason}")]
    Integrity {
        /// Peer endpoint URL.
        url: String,
        /// Mismatch detail.
        reason: String,
    },
    /// Local filesystem or destination writer I/O failure.
    #[error("shard I/O failure: {0}")]
    Io(#[from] std::io::Error),
    /// Upstream fallback closure failed or no peer advertised the requested shard size.
    #[error("shard fallback failed: {0}")]
    Fallback(String),
}

/// Validates a relative model subdirectory (`?model=<rel_subdir>`), rejecting empty paths, leading
/// slashes, backslashes, NUL bytes, drive prefixes, `.`, and `..` traversal segments.
///
/// # Errors
/// Returns [`P2pShardError::InvalidPath`] on any confinement violation.
pub fn validate_relative_model_subdir(raw: &str) -> Result<PathBuf, P2pShardError> {
    let bad = |reason: &str| P2pShardError::InvalidPath {
        param: "model",
        reason: reason.to_owned(),
    };
    if raw.is_empty() || raw.trim() != raw {
        return Err(bad(
            "model subdirectory must be non-empty without leading/trailing whitespace",
        ));
    }
    if raw.starts_with('/') || raw.contains('\\') || raw.contains('\0') || raw.contains(':') {
        return Err(bad(
            "model subdirectory must be a clean relative path without '/', '\\', ':', or NUL",
        ));
    }
    let mut clean = PathBuf::new();
    let mut count = 0usize;
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(seg) => {
                let Some(s) = seg.to_str() else {
                    return Err(bad("model subdirectory must be valid UTF-8"));
                };
                if s.is_empty() || s == "." || s == ".." || s.starts_with('.') {
                    return Err(bad("dot or hidden directory segments are not permitted"));
                }
                clean.push(s);
                count = count.saturating_add(1);
            }
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err(bad("path traversal or non-relative segment rejected"));
            }
        }
    }
    if count == 0 {
        return Err(bad(
            "model subdirectory must contain at least one path segment",
        ));
    }
    Ok(clean)
}

/// Validates a single basename shard filename (`?file=<filename>`) against traversal characters and
/// the strict `.safetensors` / `.gguf` / `.strata` (plus optional `model.safetensors.index.json`) allowlist.
///
/// # Errors
/// Returns [`P2pShardError::InvalidPath`] when disallowed.
pub fn validate_shard_filename(raw: &str, allow_index_json: bool) -> Result<&str, P2pShardError> {
    let bad = |reason: &str| P2pShardError::InvalidPath {
        param: "file",
        reason: reason.to_owned(),
    };
    if raw.is_empty() || raw.trim() != raw {
        return Err(bad("shard filename must be non-empty without whitespace"));
    }
    if raw.contains('/')
        || raw.contains('\\')
        || raw.contains('\0')
        || raw.contains("..")
        || raw.starts_with('.')
    {
        return Err(bad(
            "shard filename must be a plain non-hidden basename without path separators or '..'",
        ));
    }
    if allow_index_json && raw == MODEL_SAFETENSORS_INDEX_FILENAME {
        return Ok(raw);
    }
    let Some((stem, ext)) = raw.rsplit_once('.') else {
        return Err(bad("shard filename must carry an allowed shard extension"));
    };
    if stem.is_empty() || !ALLOWED_SHARD_EXTENSIONS.contains(&ext) {
        return Err(bad(
            "file extension not allowed (permitted: .safetensors, .gguf, .strata, model.safetensors.index.json)",
        ));
    }
    Ok(raw)
}

/// Formats a 32-byte SHA-256 digest as a 64-character lowercase ASCII hex string.
#[must_use]
pub fn format_sha256_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in digest {
        if let Some(&hi) = HEX_LOWER.get(usize::from(b >> 4)) {
            out.push(char::from(hi));
        }
        if let Some(&lo) = HEX_LOWER.get(usize::from(b & 0x0f)) {
            out.push(char::from(lo));
        }
    }
    out
}

const fn is_private_or_lan_ipv4(v4: Ipv4Addr) -> bool {
    v4.is_loopback() || v4.is_private()
}

fn unbracket_host(host: &str) -> &str {
    let trimmed = host.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
}

fn is_loopback_host(host: &str) -> bool {
    let unbracketed = unbracket_host(host);
    if unbracketed.eq_ignore_ascii_case(HOST_LOCALHOST) {
        return true;
    }
    match unbracketed.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => v6
            .to_ipv4_mapped()
            .map_or_else(|| v6.is_loopback(), |v4| v4.is_loopback()),
        Err(_not_ip) => false,
    }
}

/// Returns `true` iff `host` is loopback (`localhost`, `127/8`, `::1`), RFC-1918 private IPv4,
/// or IPv6 ULA (`fc00::/7`), evaluating IPv4-mapped IPv6 (`::ffff:0:0/96`) under the exact same
/// IPv4 rules.
///
/// Rejects link-local ranges (`169.254/16` including Cloud IMDS `169.254.169.254`, `fe80::/10`,
/// and `::ffff:169.254.*`), public WAN addresses, CGNAT/TURN relays (`100.64/10`), and public
/// DNS hostnames so metered, relayed, or metadata endpoints never carry P2P shard requests.
#[must_use]
pub fn is_private_or_lan_host(host: &str) -> bool {
    let unbracketed = unbracket_host(host);
    if unbracketed.eq_ignore_ascii_case(HOST_LOCALHOST) {
        return true;
    }
    let parsed = match unbracketed.parse::<IpAddr>() {
        Ok(ip) => ip,
        Err(_not_ip) => return false,
    };
    match parsed {
        IpAddr::V4(v4) => is_private_or_lan_ipv4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(mapped) => is_private_or_lan_ipv4(mapped),
            None => v6.is_loopback() || v6.is_unique_local(),
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_client {
    use std::{
        io::{Read as _, Seek as _, SeekFrom, Write},
        path::{Path, PathBuf},
        time::Duration,
    };

    use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
    use sha2::{Digest as _, Sha256};

    use super::{
        HEADER_RANGE_SHA256, P2P_SHARD_MAX_WINDOW_BYTES, P2P_SHARD_MIN_UNPLUGGED_BATTERY_PERCENT,
        P2P_SHARD_STREAM_CHUNK_BYTES, P2pPeerEndpoint, P2pShardError, P2pShardStats,
        PART_FILE_SUFFIX, SHARD_INVENTORY_PATH, SHARD_RANGE_PATH, ShardFileDescriptor,
        ShardInventoryResponse, format_sha256_hex, is_loopback_host, is_private_or_lan_host,
        validate_relative_model_subdir, validate_shard_filename,
    };
    use crate::ring_stream::constant_time_eq_bytes;

    const DEFAULT_P2P_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
    const DEFAULT_P2P_WINDOW_TIMEOUT: Duration = Duration::from_secs(30);

    /// Healthy LAN peer discovered via `/v1/flm/shards/inventory` with its advertised shard files.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DiscoveredShardPeer {
        /// Peer base URL and optional credential.
        pub peer: P2pPeerEndpoint,
        /// Shard descriptors currently served by this peer.
        pub files: Vec<ShardFileDescriptor>,
    }

    impl DiscoveredShardPeer {
        /// Looks up the exact advertised byte size for `file_name`, if present on this peer.
        #[must_use]
        pub fn file_size(&self, file_name: &str) -> Option<u64> {
            self.files
                .iter()
                .find(|entry| entry.name == file_name)
                .map(|entry| entry.size_bytes)
        }
    }

    /// Flow-controlled P2P LAN shard downloader streaming verified `<= 8 MiB` byte-range windows.
    #[derive(Debug)]
    pub struct P2pShardDownloader {
        peers: Vec<P2pPeerEndpoint>,
        window_bytes: u64,
        allow_non_lan_peers: bool,
        timeout: Duration,
        client: reqwest::blocking::Client,
    }

    impl P2pShardDownloader {
        /// Constructs a [`P2pShardDownloader`] defaulting to `8 MiB` windows and LAN-only peers.
        ///
        /// # Errors
        /// Returns [`P2pShardError::Transport`] if the pooled HTTP client cannot be initialized.
        pub fn new(peers: Vec<P2pPeerEndpoint>) -> Result<Self, P2pShardError> {
            match rustls::crypto::CryptoProvider::install_default(
                rustls::crypto::aws_lc_rs::default_provider(),
            ) {
                Ok(()) => tracing::debug!("Installed rustls provider for P2pShardDownloader"),
                Err(err) => tracing::trace!(error = ?err, "rustls provider already active"),
            }
            let client = reqwest::blocking::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .tcp_nodelay(true)
                .connect_timeout(DEFAULT_P2P_CONNECT_TIMEOUT)
                .build()
                .map_err(|err| P2pShardError::Transport {
                    url: "client".to_owned(),
                    reason: err.to_string(),
                })?;
            Ok(Self {
                peers,
                window_bytes: P2P_SHARD_MAX_WINDOW_BYTES,
                allow_non_lan_peers: false,
                timeout: DEFAULT_P2P_WINDOW_TIMEOUT,
                client,
            })
        }

        /// Overrides the per-request flow-control window size (`1..=8 MiB`).
        ///
        /// # Errors
        /// Returns [`P2pShardError::InvalidRange`] if `window_bytes == 0` or exceeds `8 MiB`.
        pub fn with_window_bytes(mut self, window_bytes: u64) -> Result<Self, P2pShardError> {
            if window_bytes == 0 || window_bytes > P2P_SHARD_MAX_WINDOW_BYTES {
                return Err(P2pShardError::InvalidRange(format!(
                    "window_bytes ({window_bytes}) must lie in 1..={P2P_SHARD_MAX_WINDOW_BYTES}"
                )));
            }
            self.window_bytes = window_bytes;
            Ok(self)
        }

        /// Explicitly permits or forbids non-private/WAN peer hosts (`false` by default).
        #[must_use]
        pub const fn with_allow_non_lan_peers(mut self, allow: bool) -> Self {
            self.allow_non_lan_peers = allow;
            self
        }

        /// Overrides the per-window HTTP read timeout.
        #[must_use]
        pub const fn with_timeout(mut self, timeout: Duration) -> Self {
            self.timeout = timeout;
            self
        }

        /// Configured maximum window size in bytes (`<= 8 MiB`).
        #[must_use]
        pub const fn window_bytes(&self) -> u64 {
            self.window_bytes
        }

        /// Minimum unplugged battery threshold constant exposed for diagnostics.
        #[must_use]
        pub const fn min_unplugged_battery_percent() -> u8 {
            P2P_SHARD_MIN_UNPLUGGED_BATTERY_PERCENT
        }

        /// Validates `peer`'s URL scheme, cleartext bearer-token policy, and LAN-only host policy.
        ///
        /// # Errors
        /// Returns [`P2pShardError::InvalidPeerUrl`] when the URL is malformed, sends a Bearer
        /// credential over cleartext `http://` to a non-loopback host, or targets a disallowed host.
        pub fn validate_peer_endpoint(&self, peer: &P2pPeerEndpoint) -> Result<(), P2pShardError> {
            let has_bearer = has_non_empty_bearer(peer.bearer_token.as_deref());
            self.validate_eligible_peer_url(&peer.base_url, has_bearer)
                .map(|_url| ())
        }

        fn validate_eligible_peer_url(
            &self,
            base_url: &str,
            has_bearer: bool,
        ) -> Result<reqwest::Url, P2pShardError> {
            let url =
                reqwest::Url::parse(base_url).map_err(|err| P2pShardError::InvalidPeerUrl {
                    url: base_url.to_owned(),
                    reason: err.to_string(),
                })?;
            if !matches!(url.scheme(), "http" | "https") {
                return Err(P2pShardError::InvalidPeerUrl {
                    url: base_url.to_owned(),
                    reason: "scheme must be http or https".to_owned(),
                });
            }
            let Some(host) = url.host_str() else {
                return Err(P2pShardError::InvalidPeerUrl {
                    url: base_url.to_owned(),
                    reason: "missing host".to_owned(),
                });
            };
            if has_bearer && url.scheme() == "http" && !is_loopback_host(host) {
                return Err(P2pShardError::InvalidPeerUrl {
                    url: base_url.to_owned(),
                    reason: format!(
                        "refusing to send Authorization: Bearer over cleartext http:// to non-loopback host '{host}'"
                    ),
                });
            }
            if !self.allow_non_lan_peers && !is_private_or_lan_host(host) {
                return Err(P2pShardError::InvalidPeerUrl {
                    url: base_url.to_owned(),
                    reason: format!(
                        "refusing non-private/WAN or link-local host '{host}' for P2P shard transfer"
                    ),
                });
            }
            Ok(url)
        }

        /// Queries healthy eligible LAN peers' `/v1/flm/shards/inventory` for `model_subdir`.
        ///
        /// Non-LAN/WAN hosts (unless opted in), link-local addresses, cleartext non-loopback
        /// Bearer targets, unreachable peers, and battery-paused peers (`serving_enabled == false`)
        /// are cleanly skipped.
        ///
        /// # Errors
        /// Returns [`P2pShardError::InvalidPath`] if `model_subdir` fails confinement checks.
        pub fn discover_model_peers(
            &self,
            model_subdir: &str,
        ) -> Result<Vec<DiscoveredShardPeer>, P2pShardError> {
            let _rel = validate_relative_model_subdir(model_subdir)?;
            let mut out = Vec::new();
            for peer in &self.peers {
                let has_bearer = has_non_empty_bearer(peer.bearer_token.as_deref());
                let base = match self.validate_eligible_peer_url(&peer.base_url, has_bearer) {
                    Ok(u) => u,
                    Err(err) => {
                        tracing::debug!(peer = %peer.base_url, error = %err, "Skipping ineligible P2P shard peer");
                        continue;
                    }
                };
                let mut inv_url = match base.join(SHARD_INVENTORY_PATH) {
                    Ok(u) => u,
                    Err(err) => {
                        tracing::debug!(peer = %peer.base_url, error = %err, "Invalid inventory URL");
                        continue;
                    }
                };
                inv_url.query_pairs_mut().append_pair("model", model_subdir);
                let auth_hdrs = match build_bearer_headers(
                    &peer.base_url,
                    peer.bearer_token.as_deref(),
                ) {
                    Ok(h) => h,
                    Err(err) => {
                        tracing::warn!(peer = %peer.base_url, error = %err, "Invalid peer bearer token");
                        continue;
                    }
                };
                let resp = match self
                    .client
                    .get(inv_url)
                    .timeout(self.timeout)
                    .headers(auth_hdrs)
                    .send()
                {
                    Ok(r) => r,
                    Err(err) => {
                        tracing::debug!(peer = %peer.base_url, error = %err, "P2P inventory probe failed");
                        continue;
                    }
                };
                if !resp.status().is_success() {
                    tracing::debug!(
                        peer = %peer.base_url,
                        status = resp.status().as_u16(),
                        "P2P shard peer rejected inventory request"
                    );
                    continue;
                }
                let inv: ShardInventoryResponse = match resp.json() {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        tracing::debug!(peer = %peer.base_url, error = %err, "Invalid inventory JSON");
                        continue;
                    }
                };
                if inv.serving_enabled && !inv.files.is_empty() {
                    out.push(DiscoveredShardPeer {
                        peer: peer.clone(),
                        files: inv.files,
                    });
                }
            }
            Ok(out)
        }

        /// Streams `[start, start + len)` of `(model_subdir, file_name)` into `dst` across
        /// `<= 8 MiB` SHA-256-verified windows, calling `fallback(range_start, range_len, writer)`
        /// whenever no peer serves a window or every peer fails mid-transfer.
        ///
        /// # Errors
        /// Returns [`P2pShardError`] on invalid path/range, writer error, or failed fallback.
        pub fn download_range_with_fallback<W, F>(
            &self,
            model_subdir: &str,
            file_name: &str,
            start: u64,
            len: u64,
            dst: &mut W,
            mut fallback: F,
        ) -> Result<P2pShardStats, P2pShardError>
        where
            W: Write,
            F: FnMut(u64, u64, &mut dyn Write) -> Result<(), P2pShardError>,
        {
            let _rel = validate_relative_model_subdir(model_subdir)?;
            let clean_file = validate_shard_filename(file_name, true)?;
            if len == 0 {
                return Ok(P2pShardStats::default());
            }
            let end = start.checked_add(len).ok_or_else(|| {
                P2pShardError::InvalidRange("start + len overflows u64".to_owned())
            })?;
            let discovered = self.discover_model_peers(model_subdir)?;
            let eligible: Vec<&P2pPeerEndpoint> = discovered
                .iter()
                .filter(|d| d.file_size(clean_file).is_some_and(|sz| sz >= end))
                .map(|d| &d.peer)
                .collect();
            self.transfer_windows_unseekable(
                (model_subdir, clean_file),
                (start, end),
                &eligible,
                dst,
                &mut fallback,
            )
        }

        /// Downloads a complete shard file atomically via `<dest_path>.part` + `rename` using
        /// `64 KiB` streaming chunks across `<= 8 MiB` SHA-256-verified windows (rewinding `.part`
        /// cleanly on any mid-window peer disconnect or digest failure before retrying/fallback).
        ///
        /// # Errors
        /// Returns [`P2pShardError`] on invalid path, missing size when no peer advertises the
        /// file, fallback failure, or filesystem I/O failure.
        pub fn download_file_with_fallback<F>(
            &self,
            model_subdir: &str,
            file_name: &str,
            expected_size: Option<u64>,
            dest_path: &Path,
            mut fallback: F,
        ) -> Result<P2pShardStats, P2pShardError>
        where
            F: FnMut(u64, u64, &mut dyn Write) -> Result<(), P2pShardError>,
        {
            let _rel = validate_relative_model_subdir(model_subdir)?;
            let clean_file = validate_shard_filename(file_name, true)?;
            let discovered = self.discover_model_peers(model_subdir)?;
            let total_size = match expected_size {
                Some(sz) => sz,
                None => discovered
                    .iter()
                    .find_map(|d| d.file_size(clean_file))
                    .ok_or_else(|| {
                        P2pShardError::Fallback(format!(
                            "no healthy LAN peer advertised shard '{clean_file}' and expected_size is None"
                        ))
                    })?,
            };
            let eligible: Vec<&P2pPeerEndpoint> = discovered
                .iter()
                .filter(|d| d.file_size(clean_file) == Some(total_size))
                .map(|d| &d.peer)
                .collect();

            if let Some(parent) = dest_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let part_path = part_path_for(dest_path);
            let result = self.write_part_file(
                &part_path,
                model_subdir,
                clean_file,
                total_size,
                &eligible,
                &mut fallback,
            );
            match result {
                Ok(stats) => {
                    if let Err(err) = std::fs::rename(&part_path, dest_path) {
                        cleanup_part_file(&part_path);
                        return Err(P2pShardError::Io(err));
                    }
                    Ok(stats)
                }
                Err(err) => {
                    cleanup_part_file(&part_path);
                    Err(err)
                }
            }
        }

        fn write_part_file<F>(
            &self,
            part_path: &Path,
            model_subdir: &str,
            file_name: &str,
            total_size: u64,
            eligible: &[&P2pPeerEndpoint],
            fallback: &mut F,
        ) -> Result<P2pShardStats, P2pShardError>
        where
            F: FnMut(u64, u64, &mut dyn Write) -> Result<(), P2pShardError>,
        {
            let mut file = std::fs::File::create(part_path)?;
            let mut chunk_buf = vec![0_u8; P2P_SHARD_STREAM_CHUNK_BYTES];
            let mut stats = P2pShardStats::default();
            let mut cursor = 0_u64;
            let mut win_idx = 0_usize;
            while cursor < total_size {
                let span = (total_size - cursor).min(self.window_bytes);
                let win_end = cursor + span;
                let mut fetched = false;
                for offset in 0..eligible.len() {
                    let idx = win_idx.saturating_add(offset).rem_euclid(eligible.len());
                    let Some(&peer) = eligible.get(idx) else {
                        continue;
                    };
                    file.seek(SeekFrom::Start(cursor))?;
                    match self.stream_verified_window(
                        peer,
                        (model_subdir, file_name),
                        (cursor, win_end),
                        &mut chunk_buf,
                        &mut file,
                    ) {
                        Ok(()) => {
                            stats.windows_fetched = stats.windows_fetched.saturating_add(1);
                            stats.bytes_from_peers = stats.bytes_from_peers.saturating_add(span);
                            fetched = true;
                            break;
                        }
                        Err(err) => {
                            tracing::debug!(
                                peer = %peer.base_url,
                                start = cursor,
                                end = win_end,
                                error = %err,
                                "P2P shard window failed; rewinding .part and trying next peer/origin"
                            );
                        }
                    }
                }
                if !fetched {
                    file.seek(SeekFrom::Start(cursor))?;
                    file.set_len(cursor)?;
                    let mut counting = CountingWriter {
                        inner: &mut file,
                        written: 0,
                    };
                    fallback(cursor, span, &mut counting)?;
                    if counting.written != span {
                        return Err(P2pShardError::Fallback(format!(
                            "fallback wrote {} bytes for [{cursor}, {win_end}), expected {span}",
                            counting.written
                        )));
                    }
                    stats.fallback_ranges = stats.fallback_ranges.saturating_add(1);
                }
                cursor = win_end;
                win_idx = win_idx.saturating_add(1);
            }
            file.set_len(total_size)?;
            file.sync_all()?;
            Ok(stats)
        }

        fn transfer_windows_unseekable<W, F>(
            &self,
            target: (&str, &str),
            bounds: (u64, u64),
            eligible: &[&P2pPeerEndpoint],
            dst: &mut W,
            fallback: &mut F,
        ) -> Result<P2pShardStats, P2pShardError>
        where
            W: Write,
            F: FnMut(u64, u64, &mut dyn Write) -> Result<(), P2pShardError>,
        {
            let (start, end) = bounds;
            let mut scratch_file = create_ephemeral_window_file()?;
            let mut chunk_buf = vec![0_u8; P2P_SHARD_STREAM_CHUNK_BYTES];
            let mut stats = P2pShardStats::default();
            let mut cursor = start;
            let mut win_idx = 0_usize;
            while cursor < end {
                let span = (end - cursor).min(self.window_bytes);
                let win_end = cursor + span;
                let mut fetched = false;
                for offset in 0..eligible.len() {
                    let idx = win_idx.saturating_add(offset).rem_euclid(eligible.len());
                    let Some(&peer) = eligible.get(idx) else {
                        continue;
                    };
                    let scratch = scratch_file.file_mut()?;
                    scratch.seek(SeekFrom::Start(0))?;
                    scratch.set_len(0)?;
                    match self.stream_verified_window(
                        peer,
                        target,
                        (cursor, win_end),
                        &mut chunk_buf,
                        scratch,
                    ) {
                        Ok(()) => {
                            scratch.seek(SeekFrom::Start(0))?;
                            copy_bounded(scratch, dst, span, &mut chunk_buf)?;
                            stats.windows_fetched = stats.windows_fetched.saturating_add(1);
                            stats.bytes_from_peers = stats.bytes_from_peers.saturating_add(span);
                            fetched = true;
                            break;
                        }
                        Err(err) => {
                            tracing::debug!(
                                peer = %peer.base_url,
                                start = cursor,
                                end = win_end,
                                error = %err,
                                "P2P shard range window failed; advancing to next peer/fallback"
                            );
                        }
                    }
                }
                if !fetched {
                    let mut counting = CountingWriter {
                        inner: dst,
                        written: 0,
                    };
                    fallback(cursor, span, &mut counting)?;
                    if counting.written != span {
                        return Err(P2pShardError::Fallback(format!(
                            "fallback wrote {} bytes for [{cursor}, {win_end}), expected {span}",
                            counting.written
                        )));
                    }
                    stats.fallback_ranges = stats.fallback_ranges.saturating_add(1);
                }
                cursor = win_end;
                win_idx = win_idx.saturating_add(1);
            }
            Ok(stats)
        }

        fn stream_verified_window<W: Write>(
            &self,
            peer: &P2pPeerEndpoint,
            target: (&str, &str),
            window: (u64, u64),
            chunk_buf: &mut [u8],
            dst: &mut W,
        ) -> Result<(), P2pShardError> {
            let (model_subdir, file_name) = target;
            let (start, end) = window;
            let expected_len = end.saturating_sub(start);
            let has_bearer = has_non_empty_bearer(peer.bearer_token.as_deref());
            let base = self.validate_eligible_peer_url(&peer.base_url, has_bearer)?;
            let mut url =
                base.join(SHARD_RANGE_PATH)
                    .map_err(|err| P2pShardError::InvalidPeerUrl {
                        url: peer.base_url.clone(),
                        reason: err.to_string(),
                    })?;
            url.query_pairs_mut()
                .append_pair("model", model_subdir)
                .append_pair("file", file_name)
                .append_pair("start", &start.to_string())
                .append_pair("end", &end.to_string())
                .append_pair("window", &self.window_bytes.to_string())
                .append_pair("sha256", "1");
            let url_str = url.to_string();
            let hdrs = build_bearer_headers(&url_str, peer.bearer_token.as_deref())?;
            let mut resp = self
                .client
                .get(url)
                .timeout(self.timeout)
                .headers(hdrs)
                .send()
                .map_err(|err| P2pShardError::Transport {
                    url: url_str.clone(),
                    reason: err.to_string(),
                })?;
            if !resp.status().is_success() {
                return Err(P2pShardError::Transport {
                    url: url_str,
                    reason: format!("peer returned HTTP {}", resp.status().as_u16()),
                });
            }
            let expected_sha = resp
                .headers()
                .get(HEADER_RANGE_SHA256)
                .ok_or_else(|| P2pShardError::Integrity {
                    url: url_str.clone(),
                    reason: format!("missing {HEADER_RANGE_SHA256} header"),
                })?
                .to_str()
                .map_err(|err| P2pShardError::Integrity {
                    url: url_str.clone(),
                    reason: format!("invalid {HEADER_RANGE_SHA256} header: {err}"),
                })?
                .trim()
                .to_ascii_lowercase();

            let mut hasher = Sha256::new();
            let mut received = 0_u64;
            loop {
                let n = resp
                    .read(chunk_buf)
                    .map_err(|err| P2pShardError::Transport {
                        url: url_str.clone(),
                        reason: err.to_string(),
                    })?;
                if n == 0 {
                    break;
                }
                received = received.saturating_add(n as u64);
                if received > expected_len {
                    return Err(P2pShardError::Integrity {
                        url: url_str,
                        reason: format!(
                            "peer streamed > {expected_len} bytes for window [{start}, {end})"
                        ),
                    });
                }
                let slice = chunk_buf.get(..n).unwrap_or(&[]);
                hasher.update(slice);
                dst.write_all(slice)?;
            }
            if received != expected_len {
                return Err(P2pShardError::Integrity {
                    url: url_str,
                    reason: format!(
                        "short shard window [{start}, {end}): got {received} B, expected {expected_len} B"
                    ),
                });
            }
            let digest = hasher.finalize();
            let mut raw_digest = [0_u8; 32];
            raw_digest.copy_from_slice(&digest);
            let actual_sha = format_sha256_hex(&raw_digest);
            if !constant_time_eq_bytes(actual_sha.as_bytes(), expected_sha.as_bytes()) {
                return Err(P2pShardError::Integrity {
                    url: url_str,
                    reason: format!(
                        "SHA-256 mismatch on [{start}, {end}): got {actual_sha}, header {expected_sha}"
                    ),
                });
            }
            Ok(())
        }
    }

    struct CountingWriter<'a, W: Write> {
        inner: &'a mut W,
        written: u64,
    }

    impl<W: Write> Write for CountingWriter<'_, W> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.inner.write(buf)?;
            self.written = self.written.saturating_add(n as u64);
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    fn has_non_empty_bearer(bearer_token: Option<&str>) -> bool {
        bearer_token.is_some_and(|tok| !tok.trim().is_empty())
    }

    fn build_bearer_headers(
        url: &str,
        bearer_token: Option<&str>,
    ) -> Result<HeaderMap, P2pShardError> {
        let mut map = HeaderMap::new();
        if let Some(tok) = bearer_token {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                let mut val =
                    HeaderValue::from_str(&format!("Bearer {trimmed}")).map_err(|err| {
                        P2pShardError::InvalidPeerUrl {
                            url: url.to_owned(),
                            reason: format!("invalid bearer token header: {err}"),
                        }
                    })?;
                val.set_sensitive(true);
                map.insert(AUTHORIZATION, val);
            }
        }
        Ok(map)
    }

    fn part_path_for(dest: &Path) -> PathBuf {
        let mut os = dest.as_os_str().to_os_string();
        os.push(PART_FILE_SUFFIX);
        PathBuf::from(os)
    }

    fn cleanup_part_file(part_path: &Path) {
        if let Err(err) = std::fs::remove_file(part_path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(path = %part_path.display(), error = %err, "Failed removing stale .part shard file");
        }
    }

    struct EphemeralWindowFile {
        file: Option<std::fs::File>,
        path: PathBuf,
    }

    impl EphemeralWindowFile {
        fn file_mut(&mut self) -> Result<&mut std::fs::File, std::io::Error> {
            self.file.as_mut().ok_or_else(|| {
                std::io::Error::other("ephemeral P2P shard scratch window already closed")
            })
        }
    }

    impl Drop for EphemeralWindowFile {
        fn drop(&mut self) {
            drop(self.file.take());
            if let Err(err) = std::fs::remove_file(&self.path)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                tracing::debug!(
                    path = %self.path.display(),
                    error = %err,
                    "Failed removing ephemeral P2P shard scratch window file"
                );
            }
        }
    }

    fn create_ephemeral_window_file() -> Result<EphemeralWindowFile, std::io::Error> {
        let mut rng_bytes = [0_u8; 16];
        let rand_suffix = match ring::rand::SecureRandom::fill(
            &ring::rand::SystemRandom::new(),
            &mut rng_bytes,
        ) {
            Ok(()) => u128::from_le_bytes(rng_bytes),
            Err(err) => {
                tracing::debug!(error = ?err, "SystemRandom unavailable for scratch window name");
                u128::from(std::process::id())
            }
        };
        let path = std::env::temp_dir().join(format!("flm-p2p-win-{rand_suffix:032x}.tmp"));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(EphemeralWindowFile {
            file: Some(file),
            path,
        })
    }

    fn copy_bounded<R: std::io::Read, W: Write>(
        src: &mut R,
        dst: &mut W,
        mut remaining: u64,
        buf: &mut [u8],
    ) -> Result<(), std::io::Error> {
        while remaining > 0 {
            let cap = match usize::try_from(remaining) {
                Ok(rem) => rem.min(buf.len()),
                Err(_overflow) => buf.len(),
            };
            let slice = buf.get_mut(..cap).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty chunk buffer")
            })?;
            let n = src.read(slice)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short scratch window readback",
                ));
            }
            if let Some(written) = slice.get(..n) {
                dst.write_all(written)?;
            }
            remaining = remaining.saturating_sub(n as u64);
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_client::{DiscoveredShardPeer, P2pShardDownloader};
