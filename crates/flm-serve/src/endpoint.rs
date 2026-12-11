//! Cross-platform compute-sharing endpoint descriptors and transport capability discovery.
//!
//! Shared between [`crate::Server`], [`crate::client::RemoteBackend`], CLI (`flm serve`),
//! and embedded application servers (`flm-ffi`) across Linux, macOS, Windows, Android, iOS, and Web.

#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    error::ConfigError,
    names::{PREFIX_HTTP, PREFIX_HTTPS, PREFIX_UNIX, PREFIX_WEB_FLM},
};

/// Maximum portable byte length for a Unix Domain Socket path (`103` bytes + NUL terminator).
///
/// `sockaddr_un.sun_path` is 104 bytes on macOS/iOS/BSD and 108 bytes on Linux/Android/Windows.
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;

/// Default filename for the local Unix Domain Socket.
pub const DEFAULT_UNIX_SOCKET_FILENAME: &str = "flm.sock";

/// Environment variable specifying the per-user XDG runtime directory (`$XDG_RUNTIME_DIR`).
pub const ENV_XDG_RUNTIME_DIR: &str = "XDG_RUNTIME_DIR";

/// Subdirectory inside `$XDG_RUNTIME_DIR` used for private `0700` Unix Domain Sockets (`"flm"`).
pub const PRIVATE_UDS_SUBDIR: &str = "flm";

/// Directory prefix inside `<temp_dir>` for per-UID `0700` fallback Unix Domain Sockets (`"flm-"`).
pub const PRIVATE_UDS_TEMP_PREFIX: &str = "flm-";

#[cfg(unix)]
const FALLBACK_UNIX_TMP_ROOT: &str = "/tmp";
#[cfg(unix)]
const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";
#[cfg(unix)]
const PROC_STATUS_UID_PREFIX: &str = "Uid:";
#[cfg(unix)]
const CMD_ID: &str = "id";
#[cfg(unix)]
const ARG_EFFECTIVE_UID: &str = "-u";
const SOCKET_HASH_PREFIX: &str = "flm-";
const SOCKET_EXT_SUFFIX: &str = ".sock";

/// Lifecycle model name for Android Foreground Service execution.
pub const LIFECYCLE_ANDROID_FOREGROUND_SERVICE: &str = "android_foreground_service";
/// Lifecycle model name for iOS App Group / Shortcuts / foreground execution.
pub const LIFECYCLE_IOS_APP_GROUP_AND_LOOPBACK: &str = "ios_app_group_and_loopback";
/// Lifecycle model name for Windows desktop loopback service.
pub const LIFECYCLE_WINDOWS_LOOPBACK_SERVICE: &str = "windows_loopback_service";
/// Lifecycle model name for Unix desktop daemon and Unix Domain Socket.
pub const LIFECYCLE_UNIX_DAEMON_AND_UDS: &str = "unix_daemon_and_uds";
/// Lifecycle model name for WebAssembly browser `BroadcastChannel` / `MessagePort`.
pub const LIFECYCLE_WEB_MESSAGE_CHANNEL: &str = "web_message_channel";

/// Origin transport over which an incoming HTTP/WebSocket request arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransportSource {
    /// Loopback TCP socket (`127.0.0.1` / `[::1]`).
    TcpLoopback,
    /// Non-loopback network TCP/TLS socket (`0.0.0.0`, LAN, WAN).
    TcpNetwork,
    /// Local filesystem Unix Domain Socket (`unix:///path/to/flm.sock`) with `0600` owner permissions.
    UnixDomainSocket,
    /// Browser cross-tab/iframe `BroadcastChannel` or `MessagePort` (`web+flm://`).
    WebMessageChannel,
}

/// A strongly-typed server listening or client connection endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ListenEndpoint {
    /// TCP socket endpoint (`http://127.0.0.1:11435` or `https://...`).
    Tcp {
        /// Bound or target socket address.
        addr: SocketAddr,
        /// Whether TLS (`https://`) is active on this TCP endpoint.
        tls: bool,
    },
    /// Local Unix Domain Socket endpoint (`unix:///path/to/flm.sock`).
    Unix(PathBuf),
    /// Browser `BroadcastChannel` / `MessagePort` endpoint (`web+flm://<channel>`).
    WebMessageChannel {
        /// Logical channel identifier shared across same-origin tabs/workers.
        channel_name: String,
    },
}

impl ListenEndpoint {
    /// Parse an endpoint specification URI (`unix:///path/to/flm.sock`, `http://127.0.0.1:8080`, `web+flm://default`).
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] if the specification cannot be parsed or violates platform constraints.
    pub fn parse(spec: &str) -> Result<Self, ConfigError> {
        let trimmed = spec.trim();
        if let Some(unix_rest) = trimmed.strip_prefix(PREFIX_UNIX) {
            let path = PathBuf::from(unix_rest);
            validate_unix_socket_path(&path)?;
            return Ok(Self::Unix(path));
        }
        if let Some(web_rest) = trimmed.strip_prefix(PREFIX_WEB_FLM) {
            let channel = web_rest.trim_matches('/');
            if channel.is_empty() {
                return Err(ConfigError::Invalid(
                    "web+flm:// endpoint requires a non-empty channel name".to_owned(),
                ));
            }
            return Ok(Self::WebMessageChannel {
                channel_name: channel.to_owned(),
            });
        }
        let (tls, host_port) = if let Some(rest) = trimmed.strip_prefix(PREFIX_HTTPS) {
            (true, rest.trim_end_matches('/'))
        } else if let Some(rest) = trimmed.strip_prefix(PREFIX_HTTP) {
            (false, rest.trim_end_matches('/'))
        } else {
            (false, trimmed.trim_end_matches('/'))
        };

        let addr = host_port.parse::<SocketAddr>().map_err(|e| {
            ConfigError::Invalid(format!("Invalid TCP socket address '{host_port}': {e}"))
        })?;
        Ok(Self::Tcp { addr, tls })
    }

    /// Render the canonical URI string for this endpoint.
    #[must_use]
    pub fn to_uri_string(&self) -> String {
        match self {
            Self::Tcp { addr, tls } => {
                let prefix = if *tls { PREFIX_HTTPS } else { PREFIX_HTTP };
                format!("{prefix}{addr}")
            }
            Self::Unix(path) => format!("{PREFIX_UNIX}{}", path.display()),
            Self::WebMessageChannel { channel_name } => format!("{PREFIX_WEB_FLM}{channel_name}"),
        }
    }
}

/// Platform capability matrix for on-device compute sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformComputeSharingSupport {
    /// Whether loopback TCP (`127.0.0.1:<port>`) server binding is supported.
    pub tcp_loopback: bool,
    /// Whether Unix Domain Socket (`unix://...`) listener binding is supported.
    pub unix_domain_socket: bool,
    /// Whether browser `BroadcastChannel` / `MessagePort` sharing is supported.
    pub web_message_channel: bool,
    /// Canonical lifecycle model identifier for the current target OS.
    pub lifecycle_model: &'static str,
}

impl PlatformComputeSharingSupport {
    /// Return the compile-time and runtime compute-sharing capabilities of the current target platform.
    #[must_use]
    pub const fn current() -> Self {
        let tcp_loopback = !cfg!(target_arch = "wasm32");
        let unix_domain_socket = cfg!(unix);
        let web_message_channel = cfg!(target_arch = "wasm32");
        let lifecycle_model = if cfg!(target_arch = "wasm32") {
            LIFECYCLE_WEB_MESSAGE_CHANNEL
        } else if cfg!(target_os = "android") {
            LIFECYCLE_ANDROID_FOREGROUND_SERVICE
        } else if cfg!(target_os = "ios") {
            LIFECYCLE_IOS_APP_GROUP_AND_LOOPBACK
        } else if cfg!(target_os = "windows") {
            LIFECYCLE_WINDOWS_LOOPBACK_SERVICE
        } else {
            LIFECYCLE_UNIX_DAEMON_AND_UDS
        };
        Self {
            tcp_loopback,
            unix_domain_socket,
            web_message_channel,
            lifecycle_model,
        }
    }
}

/// Validate that a filesystem path is suitable for binding a Unix Domain Socket across Linux, macOS, Android, and iOS.
///
/// # Errors
/// Returns [`ConfigError::Invalid`] if the path is empty or exceeds [`MAX_UNIX_SOCKET_PATH_BYTES`] (`103` bytes).
pub fn validate_unix_socket_path(path: &Path) -> Result<(), ConfigError> {
    let path_str = path.to_string_lossy();
    if path_str.trim().is_empty() {
        return Err(ConfigError::Invalid(
            "Unix domain socket path must not be empty".to_owned(),
        ));
    }
    if path_str.len() > MAX_UNIX_SOCKET_PATH_BYTES {
        return Err(ConfigError::Invalid(format!(
            "Unix domain socket path '{}' is {} bytes, exceeding the {} byte cross-platform sockaddr_un limit (macOS/iOS/BSD)",
            path.display(),
            path_str.len(),
            MAX_UNIX_SOCKET_PATH_BYTES
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn read_effective_uid_uncached() -> u32 {
    use std::os::unix::fs::MetadataExt as _;

    match std::fs::read_to_string(PROC_SELF_STATUS_PATH) {
        Ok(status_text) => {
            for line in status_text.lines() {
                if let Some(rest) = line.strip_prefix(PROC_STATUS_UID_PREFIX)
                    && let Some(euid_token) = rest.split_whitespace().nth(1)
                {
                    match euid_token.parse::<u32>() {
                        Ok(uid) => return uid,
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed parsing effective UID from /proc/self/status");
                        }
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "/proc/self/status unavailable; falling back to POSIX `id -u`");
        }
    }

    match std::process::Command::new(CMD_ID)
        .arg(ARG_EFFECTIVE_UID)
        .output()
    {
        Ok(output) if output.status.success() => match std::str::from_utf8(&output.stdout) {
            Ok(stdout_str) => match stdout_str.trim().parse::<u32>() {
                Ok(uid) => return uid,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed parsing `id -u` output as u32");
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "Non-UTF-8 stdout from `id -u`");
            }
        },
        Ok(output) => {
            tracing::debug!(status = ?output.status, "`id -u` exited with non-zero status");
        }
        Err(err) => {
            tracing::debug!(error = %err, "Failed executing `id -u`");
        }
    }

    match std::fs::metadata(std::env::temp_dir()) {
        Ok(meta) => meta.uid(),
        Err(err) => {
            tracing::warn!(error = %err, "Failed reading temp_dir metadata for fallback UID");
            0
        }
    }
}

/// Return the effective OS user ID (`euid`) of the current process on Unix platforms (`L177.B.1`).
#[cfg(unix)]
#[must_use]
pub fn current_effective_uid() -> u32 {
    static EFFECTIVE_UID: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *EFFECTIVE_UID.get_or_init(read_effective_uid_uncached)
}

fn short_socket_filename_for_dir(base_dir: &Path) -> String {
    let digest = Sha256::digest(base_dir.to_string_lossy().as_bytes());
    let mut name = String::with_capacity(SOCKET_HASH_PREFIX.len() + 12 + SOCKET_EXT_SUFFIX.len());
    name.push_str(SOCKET_HASH_PREFIX);
    for &b in digest.iter().take(6) {
        name.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        name.push(char::from_digit(u32::from(b & 0x0f), 16).unwrap_or('0'));
    }
    name.push_str(SOCKET_EXT_SUFFIX);
    name
}

/// Compute an optimal, length-safe Unix Domain Socket path using an explicit optional
/// `$XDG_RUNTIME_DIR` override (`L177.B.1`).
///
/// Prefers `<base_dir>/flm.sock` when within [`MAX_UNIX_SOCKET_PATH_BYTES`], otherwise
/// `<xdg_runtime_dir>/flm/flm-<hash>.sock` when non-empty and within [`MAX_UNIX_SOCKET_PATH_BYTES`],
/// otherwise `<temp_dir>/flm-<uid>/flm-<hash>.sock` on Unix (`<temp_dir>/flm/flm-<hash>.sock` on non-Unix).
#[must_use]
pub fn resolve_safe_unix_socket_path_with_xdg(
    base_dir: &Path,
    xdg_runtime_dir: Option<&Path>,
) -> PathBuf {
    let candidate = base_dir.join(DEFAULT_UNIX_SOCKET_FILENAME);
    if validate_unix_socket_path(&candidate).is_ok() {
        return candidate;
    }
    let sock_filename = short_socket_filename_for_dir(base_dir);
    if let Some(xdg_dir) = xdg_runtime_dir
        && !xdg_dir.to_string_lossy().trim().is_empty()
    {
        let xdg_candidate = xdg_dir.join(PRIVATE_UDS_SUBDIR).join(&sock_filename);
        if validate_unix_socket_path(&xdg_candidate).is_ok() {
            return xdg_candidate;
        }
    }
    #[cfg(unix)]
    {
        let uid = current_effective_uid();
        let dir_name = format!("{PRIVATE_UDS_TEMP_PREFIX}{uid}");
        let temp_candidate = std::env::temp_dir().join(&dir_name).join(&sock_filename);
        if validate_unix_socket_path(&temp_candidate).is_ok() {
            return temp_candidate;
        }
        PathBuf::from(FALLBACK_UNIX_TMP_ROOT)
            .join(dir_name)
            .join(sock_filename)
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir()
            .join(PRIVATE_UDS_SUBDIR)
            .join(sock_filename)
    }
}

/// Compute an optimal, length-safe Unix Domain Socket path for a given application data directory.
///
/// If `<base_dir>/flm.sock` fits within [`MAX_UNIX_SOCKET_PATH_BYTES`] (103 bytes), returns it directly.
/// Otherwise prefers `$XDG_RUNTIME_DIR/flm/flm-<hash>.sock`, falling back to a private user-scoped
/// `<temp_dir>/flm-<uid>/flm-<hash>.sock` directory (`L177.B.1`).
#[must_use]
pub fn resolve_safe_unix_socket_path(base_dir: &Path) -> PathBuf {
    let xdg_env = std::env::var_os(ENV_XDG_RUNTIME_DIR)
        .map(PathBuf::from)
        .filter(|p| !p.to_string_lossy().trim().is_empty());
    resolve_safe_unix_socket_path_with_xdg(base_dir, xdg_env.as_deref())
}

/// Authentication policy for connections arriving over a `0600` Unix Domain Socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UnixSocketAuthPolicy {
    /// Trust any peer connecting over the `0600` Unix Domain Socket as the local OS user (`unix-peer`).
    #[default]
    TrustLocalUser,
    /// Require a valid `Authorization: Bearer <token>` header even over the Unix Domain Socket.
    RequireBearerToken,
}

impl UnixSocketAuthPolicy {
    /// Returns `true` when connections on the `0600` Unix Domain Socket are trusted without a Bearer token.
    #[must_use]
    pub const fn trusts_local_user(self) -> bool {
        matches!(self, Self::TrustLocalUser)
    }
}
