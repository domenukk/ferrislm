//! HTTP and HTTPS server transport, listener binding, and graceful shutdown signal handling.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.2: `axum` HTTP/HTTPS server on `tokio` runtime with
//! graceful shutdown handling SIGINT (Ctrl+C) and SIGTERM, and native TLS support via `rustls`.

#![forbid(unsafe_code)]

use std::{
    fs, io,
    net::SocketAddr,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use rustls_pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs1KeyDer, PrivatePkcs8KeyDer, PrivateSec1KeyDer,
};
use tokio::sync::watch;
use tokio_rustls::TlsAcceptor;

pub use crate::auth::{
    self, ERROR_CODE_EXPERT_THRASH_THROTTLED, ERROR_CODE_TENANT_QUEUE_EXCEEDED,
    ERROR_CODE_TENANT_RATE_LIMIT_EXCEEDED, HEADER_EXPERT_BYTES_ALT, HEADER_EXPERT_BYTES_READ,
    HEADER_TENANT_ID, HEADER_TENANT_RETAINED_SESSIONS, PerKeyTenantPolicy, TenantAdmissionGuard,
    TenantMiddlewareState, TenantQuotaController, attach_tenant_quota_layer,
    quota_error_to_api_error, tenant_quota_middleware,
};
use crate::{
    backend::InferenceBackend,
    config::ServeConfig,
    names,
    router::build_router,
    state::{AppState, TrajectoryStoreAttachment},
};

fn load_certificates_from_pem(path: &Path) -> io::Result<Vec<CertificateDer<'static>>> {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) => {
            return Err(io::Error::new(
                err.kind(),
                format!("{}: {err}", names::MSG_TLS_FILE_READ_FAILED),
            ));
        }
    };
    let mut certs = Vec::new();
    let mut cursor = 0;

    while let Some(start_rel) = content
        .get(cursor..)
        .and_then(|s| s.find(names::PEM_CERT_BEGIN))
    {
        let start = cursor
            .saturating_add(start_rel)
            .saturating_add(names::PEM_CERT_BEGIN.len());
        let Some(end_rel) = content
            .get(start..)
            .and_then(|s| s.find(names::PEM_CERT_END))
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed PEM certificate: missing end delimiter",
            ));
        };
        let end = start.saturating_add(end_rel);
        let b64_raw = content.get(start..end).unwrap_or("");
        let b64_clean: String = b64_raw.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = match BASE64_STANDARD.decode(&b64_clean) {
            Ok(b) => b,
            Err(e) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to base64-decode PEM certificate: {e}"),
                ));
            }
        };
        certs.push(CertificateDer::from(bytes));
        cursor = end.saturating_add(names::PEM_CERT_END.len());
    }

    if certs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "No valid certificates found in PEM certificate file",
        ));
    }
    Ok(certs)
}

fn load_private_key_from_pem(path: &Path) -> io::Result<PrivateKeyDer<'static>> {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) => {
            return Err(io::Error::new(
                err.kind(),
                format!("{}: {err}", names::MSG_TLS_FILE_READ_FAILED),
            ));
        }
    };

    if let Some(start_rel) = content.find(names::PEM_PKCS8_KEY_BEGIN) {
        let start = start_rel.saturating_add(names::PEM_PKCS8_KEY_BEGIN.len());
        let Some(end_rel) = content
            .get(start..)
            .and_then(|s| s.find(names::PEM_PKCS8_KEY_END))
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed PKCS#8 PEM private key: missing end delimiter",
            ));
        };
        let end = start.saturating_add(end_rel);
        let b64_raw = content.get(start..end).unwrap_or("");
        let b64_clean: String = b64_raw.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = match BASE64_STANDARD.decode(&b64_clean) {
            Ok(b) => b,
            Err(e) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to base64-decode PKCS#8 private key: {e}"),
                ));
            }
        };
        return Ok(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(bytes)));
    }

    if let Some(start_rel) = content.find(names::PEM_PKCS1_KEY_BEGIN) {
        let start = start_rel.saturating_add(names::PEM_PKCS1_KEY_BEGIN.len());
        let Some(end_rel) = content
            .get(start..)
            .and_then(|s| s.find(names::PEM_PKCS1_KEY_END))
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed RSA PEM private key: missing end delimiter",
            ));
        };
        let end = start.saturating_add(end_rel);
        let b64_raw = content.get(start..end).unwrap_or("");
        let b64_clean: String = b64_raw.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = match BASE64_STANDARD.decode(&b64_clean) {
            Ok(b) => b,
            Err(e) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to base64-decode RSA private key: {e}"),
                ));
            }
        };
        return Ok(PrivateKeyDer::Pkcs1(PrivatePkcs1KeyDer::from(bytes)));
    }

    if let Some(start_rel) = content.find(names::PEM_SEC1_KEY_BEGIN) {
        let start = start_rel.saturating_add(names::PEM_SEC1_KEY_BEGIN.len());
        let Some(end_rel) = content
            .get(start..)
            .and_then(|s| s.find(names::PEM_SEC1_KEY_END))
        else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed EC PEM private key: missing end delimiter",
            ));
        };
        let end = start.saturating_add(end_rel);
        let b64_raw = content.get(start..end).unwrap_or("");
        let b64_clean: String = b64_raw.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = match BASE64_STANDARD.decode(&b64_clean) {
            Ok(b) => b,
            Err(e) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to base64-decode EC private key: {e}"),
                ));
            }
        };
        return Ok(PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(bytes)));
    }

    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "No supported private key (PKCS#8, PKCS#1 RSA, or SEC1 EC) found in PEM file",
    ))
}

fn load_tls_acceptor(cert_path: &Path, key_path: &Path) -> io::Result<TlsAcceptor> {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "Rustls crypto provider already set");
        }
    }

    let certs = load_certificates_from_pem(cert_path)?;
    let key = load_private_key_from_pem(key_path)?;

    let mut server_config = match rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certs, key)
    {
        Ok(cfg) => cfg,
        Err(err) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to build TLS server configuration: {err}"),
            ));
        }
    };

    server_config.alpn_protocols = vec![names::ALPN_HTTP_1_1.to_vec()];
    Ok(TlsAcceptor::from(Arc::new(server_config)))
}

#[cfg(unix)]
const PRIVATE_UDS_DIR_MODE: u32 = 0o700;
#[cfg(unix)]
const UNIX_SOCKET_FILE_MODE: u32 = 0o600;
#[cfg(unix)]
const UNIX_PERM_BITS_MASK: u32 = 0o777;
#[cfg(unix)]
const FALLBACK_UNIX_TMP_ROOT: &str = "/tmp";
#[cfg(unix)]
const SOCKET_EXTENSION: &str = "sock";

#[cfg(unix)]
fn is_private_uds_fallback_dir(sock_path: &Path, parent: &Path, euid: u32) -> bool {
    let expected_uid_dir = format!("{}{euid}", crate::endpoint::PRIVATE_UDS_TEMP_PREFIX);
    if parent == std::env::temp_dir().join(&expected_uid_dir)
        || parent == Path::new(FALLBACK_UNIX_TMP_ROOT).join(&expected_uid_dir)
    {
        return true;
    }
    if let Some(parent_parent) = parent.parent()
        && (parent_parent == std::env::temp_dir()
            || parent_parent == Path::new(FALLBACK_UNIX_TMP_ROOT))
        && parent
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|name| name.starts_with(crate::endpoint::PRIVATE_UDS_TEMP_PREFIX))
    {
        return true;
    }
    if let Some(xdg_raw) = std::env::var_os(crate::endpoint::ENV_XDG_RUNTIME_DIR)
        && !xdg_raw.is_empty()
        && parent == Path::new(&xdg_raw).join(crate::endpoint::PRIVATE_UDS_SUBDIR)
    {
        return true;
    }
    let is_flm_subdir = parent
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name == crate::endpoint::PRIVATE_UDS_SUBDIR);
    let is_hashed_sock = sock_path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name.starts_with(crate::endpoint::PRIVATE_UDS_TEMP_PREFIX))
        && sock_path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case(SOCKET_EXTENSION));
    is_flm_subdir && is_hashed_sock
}

#[cfg(unix)]
fn ensure_valid_socket_parent_dir(sock_path: &Path, parent: &Path) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};

    let created_fresh = match fs::symlink_metadata(parent) {
        Ok(existing_meta) => {
            if existing_meta.file_type().is_symlink() || !existing_meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Unix socket parent '{}' must be a real directory, not a symlink or non-directory",
                        parent.display()
                    ),
                ));
            }
            false
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(PRIVATE_UDS_DIR_MODE);
            builder.create(parent)?;
            true
        }
        Err(err) => return Err(err),
    };

    let meta = fs::symlink_metadata(parent)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Unix socket parent '{}' must be a real directory, not a symlink",
                parent.display()
            ),
        ));
    }

    let euid = crate::endpoint::current_effective_uid();
    if created_fresh || is_private_uds_fallback_dir(sock_path, parent, euid) {
        if meta.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "Private Unix socket directory '{}' is owned by uid {}, expected effective uid {euid}",
                    parent.display(),
                    meta.uid()
                ),
            ));
        }
        if (meta.permissions().mode() & UNIX_PERM_BITS_MASK) != PRIVATE_UDS_DIR_MODE {
            fs::set_permissions(parent, fs::Permissions::from_mode(PRIVATE_UDS_DIR_MODE))?;
        }
        let verified = fs::symlink_metadata(parent)?;
        if verified.file_type().is_symlink()
            || !verified.file_type().is_dir()
            || verified.uid() != euid
            || (verified.permissions().mode() & UNIX_PERM_BITS_MASK) != PRIVATE_UDS_DIR_MODE
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "Private Unix socket directory '{}' failed 0700 owner verification",
                    parent.display()
                ),
            ));
        }
    } else {
        const GROUP_OR_WORLD_WRITABLE: u32 = 0o022;
        const STICKY_BIT: u32 = 0o1000;
        let mode = meta.permissions().mode();
        if (mode & GROUP_OR_WORLD_WRITABLE) != 0 {
            if (mode & STICKY_BIT) == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "Refusing to bind Unix socket inside group/world-writable non-sticky directory '{}' (mode {:04o})",
                        parent.display(),
                        mode & 0o7777
                    ),
                ));
            }
        } else if meta.uid() != euid && meta.uid() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "Unix socket parent directory '{}' is owned by untrusted uid {} (expected {euid} or 0)",
                    parent.display(),
                    meta.uid()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn remove_stale_socket_only(sock_path: &Path) -> io::Result<()> {
    use std::os::unix::fs::FileTypeExt as _;

    match fs::symlink_metadata(sock_path) {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!(
                        "Refusing to unlink non-socket path '{}' before binding Unix domain socket",
                        sock_path.display()
                    ),
                ));
            }
            fs::remove_file(sock_path)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(unix)]
static NEXT_UDS_STAGE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(unix)]
fn bind_unix_socket_listener(
    sock_path: &Path,
) -> io::Result<(std::os::unix::net::UnixListener, std::path::PathBuf)> {
    use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};

    crate::endpoint::validate_unix_socket_path(sock_path)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let parent_opt = sock_path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent_opt {
        ensure_valid_socket_parent_dir(sock_path, parent)?;
    }
    remove_stale_socket_only(sock_path)?;

    let base_dir = parent_opt.unwrap_or_else(|| Path::new("."));
    let euid = crate::endpoint::current_effective_uid();
    let parent_meta = fs::symlink_metadata(base_dir)?;
    let parent_is_private_0700 = parent_meta.uid() == euid
        && (parent_meta.permissions().mode() & UNIX_PERM_BITS_MASK) == PRIVATE_UDS_DIR_MODE;

    let seq = NEXT_UDS_STAGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stage_dir = base_dir.join(format!(".flm-u{seq:x}"));
    let stage_sock = stage_dir.join("s");
    let can_stage = crate::endpoint::validate_unix_socket_path(&stage_sock).is_ok();

    if !parent_is_private_0700 && !can_stage {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Unix socket path '{}' in shared directory '{}' is too long for atomic 0700 staging",
                sock_path.display(),
                base_dir.display()
            ),
        ));
    }

    if can_stage {
        let mut db = fs::DirBuilder::new();
        db.mode(PRIVATE_UDS_DIR_MODE);
        db.create(&stage_dir)?;
        let stage_meta = fs::symlink_metadata(&stage_dir)?;
        if stage_meta.file_type().is_symlink()
            || !stage_meta.file_type().is_dir()
            || stage_meta.uid() != euid
        {
            if let Err(rm_err) = fs::remove_dir(&stage_dir) {
                tracing::trace!(error = %rm_err, dir = %stage_dir.display(), "staging dir cleanup after failed owner check");
            }
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Unix socket staging directory failed owner/symlink check",
            ));
        }
        if (stage_meta.permissions().mode() & UNIX_PERM_BITS_MASK) != PRIVATE_UDS_DIR_MODE {
            fs::set_permissions(&stage_dir, fs::Permissions::from_mode(PRIVATE_UDS_DIR_MODE))?;
        }
        let bind_res = (|| -> io::Result<std::os::unix::net::UnixListener> {
            let listener = std::os::unix::net::UnixListener::bind(&stage_sock)?;
            listener.set_nonblocking(true)?;
            fs::set_permissions(
                &stage_sock,
                fs::Permissions::from_mode(UNIX_SOCKET_FILE_MODE),
            )?;
            fs::rename(&stage_sock, sock_path)?;
            Ok(listener)
        })();
        if let Err(rm_err) = fs::remove_dir(&stage_dir) {
            tracing::trace!(error = %rm_err, dir = %stage_dir.display(), "staging dir cleanup after UDS bind");
        }
        let listener = bind_res?;
        return Ok((listener, sock_path.to_path_buf()));
    }

    let listener = std::os::unix::net::UnixListener::bind(sock_path)?;
    listener.set_nonblocking(true)?;
    fs::set_permissions(sock_path, fs::Permissions::from_mode(UNIX_SOCKET_FILE_MODE))?;
    Ok((listener, sock_path.to_path_buf()))
}

#[cfg(unix)]
fn cleanup_bound_socket_file(sock_path: &Path) {
    use std::os::unix::fs::FileTypeExt as _;

    match fs::symlink_metadata(sock_path) {
        Ok(meta) if meta.file_type().is_socket() => {
            if let Err(err) = fs::remove_file(sock_path) {
                tracing::debug!(path = %sock_path.display(), "Unix socket cleanup failed: {err}");
            }
        }
        Ok(_) => {
            tracing::debug!(
                path = %sock_path.display(),
                "Skipping Unix socket cleanup because path is not a socket"
            );
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => {
            tracing::debug!(
                path = %sock_path.display(),
                "Unix socket symlink_metadata failed during cleanup: {err}"
            );
        }
    }
}

/// Flm `OpenAI`-compatible HTTP and HTTPS inference server powered by Axum and Tokio.
pub struct Server {
    std_listener: std::sync::Mutex<Option<std::net::TcpListener>>,
    local_addr: SocketAddr,
    #[cfg(unix)]
    unix_listener: std::sync::Mutex<Option<std::os::unix::net::UnixListener>>,
    unix_socket_path: Option<std::path::PathBuf>,
    state: Arc<AppState>,
    tenant_controller: Arc<TenantQuotaController>,
    shutdown_tx: watch::Sender<bool>,
    shutdown_rx: watch::Receiver<bool>,
    tls_acceptor: Option<TlsAcceptor>,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server")
            .field("std_listener", &self.std_listener)
            .field("local_addr", &self.local_addr)
            .field("state", &self.state)
            .field("tenant_controller", &self.tenant_controller)
            .field("is_tls", &self.is_tls())
            .finish_non_exhaustive()
    }
}

impl Server {
    /// Bind the server without a persisted trajectory store attached.
    ///
    /// This is the standalone CLI path: trajectory and session routes answer with
    /// [`crate::state::TrajectoryStoreAttachment::NotAttached`] semantics. Embedded servers
    /// must use [`Server::bind_with_trajectory_store`].
    ///
    /// # Errors
    /// Returns an [`io::Error`] if binding the TCP socket fails or if TLS configuration is invalid/unreadable.
    pub fn bind(
        addr: &str,
        backend: Arc<dyn InferenceBackend>,
        config: ServeConfig,
    ) -> io::Result<Self> {
        Self::bind_with_trajectory_store(
            addr,
            backend,
            config,
            TrajectoryStoreAttachment::NotAttached,
        )
    }

    /// Bind the server directly to an active [`flm_runtime::Runtime`] using [`crate::inference::RuntimeBackend`] (`FLM-SERVE-1`, `L76.F.6`).
    ///
    /// # Errors
    /// Returns an [`io::Error`] if binding the TCP socket fails or if TLS configuration is invalid.
    pub fn bind_with_runtime(
        addr: &str,
        runtime: Arc<flm_runtime::Runtime>,
        config: ServeConfig,
    ) -> io::Result<Self> {
        let backend: Arc<dyn InferenceBackend> =
            Arc::new(crate::inference::RuntimeBackend::new(Arc::clone(&runtime)));
        let mut srv = Self::bind(addr, backend, config)?;
        srv.state = Arc::new(
            AppState::new(Arc::clone(&srv.state.backend), srv.state.config.clone())
                .with_runtime(runtime),
        );
        srv.tenant_controller = Arc::new(TenantQuotaController::from_state(&srv.state));
        Ok(srv)
    }

    /// Bind the server to serve an encoder / BERT model directory on `/v1/embeddings` and `/v1/rerank` (`L143.D.1`).
    ///
    /// # Errors
    /// Returns an [`io::Error`] if binding the TCP socket fails or model loading fails.
    pub fn bind_encoder_dir(
        addr: &str,
        model_dir: impl AsRef<Path>,
        config: ServeConfig,
    ) -> io::Result<Self> {
        let backend = crate::backend::BertBackend::from_model_dir(model_dir)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        Self::bind(addr, Arc::new(backend), config)
    }

    /// Bind the server to the address with the provided inference backend, configuration, and
    /// trajectory store attachment.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if binding the TCP socket fails or if TLS configuration is invalid/unreadable.
    pub fn bind_with_trajectory_store(
        addr: &str,
        backend: Arc<dyn InferenceBackend>,
        config: ServeConfig,
        trajectory_store: TrajectoryStoreAttachment,
    ) -> io::Result<Self> {
        let tls_acceptor = match (&config.tls_cert, &config.tls_key) {
            (Some(cert), Some(key)) => Some(load_tls_acceptor(cert, key)?),
            (None, None) => None,
            (Some(_), None) | (None, Some(_)) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    names::MSG_TLS_CONFIG_INCOMPLETE,
                ));
            }
        };

        let std_listener = std::net::TcpListener::bind(addr)?;
        std_listener.set_nonblocking(true)?;
        let local_addr = std_listener.local_addr()?;

        #[cfg(unix)]
        let (unix_listener, unix_socket_path) = if let Some(ref sock_path) = config.unix_socket_path
        {
            let (listener, bound_path) = bind_unix_socket_listener(sock_path)?;
            (Some(listener), Some(bound_path))
        } else {
            (None, None)
        };

        #[cfg(not(unix))]
        let unix_socket_path = if let Some(ref sock_path) = config.unix_socket_path {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "Unix domain socket listener '{}' is not supported on this platform; use TCP loopback (127.0.0.1)",
                    sock_path.display()
                ),
            ));
        } else {
            None
        };

        let state = Arc::new(match trajectory_store {
            TrajectoryStoreAttachment::Attached(app) => {
                AppState::new(backend, config).with_trajectory_store(app)
            }
            TrajectoryStoreAttachment::NotAttached => AppState::new(backend, config),
        });
        let tenant_controller = Arc::new(TenantQuotaController::from_state(&state));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        Ok(Self {
            std_listener: std::sync::Mutex::new(Some(std_listener)),
            local_addr,
            #[cfg(unix)]
            unix_listener: std::sync::Mutex::new(unix_listener),
            unix_socket_path,
            state,
            tenant_controller,
            shutdown_tx,
            shutdown_rx,
            tls_acceptor,
        })
    }

    /// Return the bound local socket address of the listener.
    ///
    /// # Errors
    /// This method is infallible and preserves compatibility with the original [`Server`] API.
    pub const fn local_addr(&self) -> io::Result<SocketAddr> {
        Ok(self.local_addr)
    }

    /// Take the pre-bound [`std::net::TcpListener`] for custom async listener loops (`flm-ffi`).
    pub fn take_std_listener(&self) -> Option<std::net::TcpListener> {
        match self.std_listener.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    /// Take the pre-bound Unix domain socket listener for custom async listener loops (`flm-ffi`).
    #[cfg(unix)]
    pub fn take_std_unix_listener(&self) -> Option<std::os::unix::net::UnixListener> {
        match self.unix_listener.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }

    /// Return the bound local Unix Domain Socket filesystem path, if configured.
    #[must_use]
    pub fn unix_socket_path(&self) -> Option<&Path> {
        self.unix_socket_path.as_deref()
    }

    /// Return all bound [`crate::endpoint::ListenEndpoint`]s active on this server.
    #[must_use]
    pub fn endpoints(&self) -> Vec<crate::endpoint::ListenEndpoint> {
        let mut out = vec![crate::endpoint::ListenEndpoint::Tcp {
            addr: self.local_addr,
            tls: self.is_tls(),
        }];
        if let Some(ref path) = self.unix_socket_path {
            out.push(crate::endpoint::ListenEndpoint::Unix(path.clone()));
        }
        out
    }

    /// Return a reference to the shared [`AppState`].
    #[must_use]
    pub const fn state(&self) -> &Arc<AppState> {
        &self.state
    }

    /// Return a reference to the server's per-key / per-tenant quota controller (`L76.F.2`).
    #[must_use]
    pub const fn tenant_controller(&self) -> &Arc<TenantQuotaController> {
        &self.tenant_controller
    }

    /// Resolve the [`flm_runtime::tenant::TenantScope`] for a configured API key name, fingerprint, or secret (`L76.F.2`).
    #[must_use]
    pub fn tenant_scope_for_key(
        &self,
        key_name_or_secret: &str,
    ) -> Option<Arc<flm_runtime::tenant::TenantScope>> {
        self.tenant_controller.scope_for_key(key_name_or_secret)
    }

    /// Resolve the [`PerKeyTenantPolicy`] for a configured API key name, fingerprint, or secret (`L76.F.2`).
    #[must_use]
    pub fn tenant_policy_for_key(&self, key_name_or_secret: &str) -> Option<PerKeyTenantPolicy> {
        self.tenant_controller.policy_for_key(key_name_or_secret)
    }

    /// Configure custom [`flm_runtime::tenant::TenantServerQuotas`] for an API key (`L76.F.2`).
    pub fn set_key_tenant_quotas(
        &self,
        key_name_or_secret: &str,
        quotas: flm_runtime::tenant::TenantServerQuotas,
    ) -> Option<Arc<flm_runtime::tenant::TenantScope>> {
        self.tenant_controller
            .set_key_quotas(key_name_or_secret, quotas)
    }

    /// Record `ExpertBytesRead` against an API key's [`flm_runtime::tenant::TenantScope`] (`L76.F.2`).
    pub fn record_key_expert_bytes(&self, key_name_or_secret: &str, bytes: u64) -> Option<u64> {
        self.tenant_controller
            .record_expert_bytes_for_key(key_name_or_secret, bytes)
    }

    /// Construct the Axum [`axum::Router`] for this server with per-tenant quota and isolation middleware attached.
    pub fn router(&self) -> axum::Router {
        let base_router = build_router(Arc::clone(&self.state));
        attach_tenant_quota_layer(
            base_router,
            Arc::clone(&self.state),
            Arc::clone(&self.tenant_controller),
        )
    }

    /// Return a handle to the server's shutdown atomic flag.
    #[must_use]
    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.state.shutdown)
    }

    /// Return whether TLS is enabled on this server instance.
    #[must_use]
    pub const fn is_tls(&self) -> bool {
        self.tls_acceptor.is_some()
    }

    /// Signal the server to begin graceful shutdown and unlink any bound Unix Domain Socket.
    pub fn shutdown(&self) {
        self.state.trigger_shutdown();
        if let Err(e) = self.shutdown_tx.send(true) {
            tracing::debug!("Shutdown signal send failed: {e}");
        }
        #[cfg(unix)]
        if let Some(ref sock_path) = self.unix_socket_path {
            cleanup_bound_socket_file(sock_path);
        }
    }

    /// Run the server asynchronously until signaled to shut down.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if listener taking or serving fails.
    pub async fn run(&self) -> io::Result<()> {
        let std_listener = {
            let mut guard = match self.std_listener.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(listener) = guard.take() {
                listener
            } else {
                let rebound = std::net::TcpListener::bind(self.local_addr)?;
                rebound.set_nonblocking(true)?;
                rebound
            }
        };
        let listener = tokio::net::TcpListener::from_std(std_listener)?;
        let router = self.router();
        let shutdown_rx = self.shutdown_rx.clone();

        #[cfg(unix)]
        let unix_task = if let Some(std_unix) = self.take_std_unix_listener() {
            let tokio_unix = tokio::net::UnixListener::from_std(std_unix)?;
            let unix_router = router.clone().layer(axum::Extension(
                crate::endpoint::TransportSource::UnixDomainSocket,
            ));
            let unix_shutdown_rx = shutdown_rx.clone();
            Some(tokio::spawn(async move {
                run_unix_server(tokio_unix, unix_router, unix_shutdown_rx).await
            }))
        } else {
            None
        };

        if let Some(ref acceptor) = self.tls_acceptor {
            tracing::info!(addr = %self.local_addr, "Serving HTTPS endpoints on Axum with Rustls");
            run_tls_server(
                listener,
                router,
                acceptor.clone(),
                self.state.config.read_timeout,
                shutdown_rx,
            )
            .await?;
        } else {
            tracing::info!(addr = %self.local_addr, "Serving HTTP endpoints on Axum");
            let serve_future = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            );
            let shutdown_signal = wait_for_shutdown(shutdown_rx);

            if let Err(e) = serve_future.with_graceful_shutdown(shutdown_signal).await {
                tracing::error!("Server error during execution: {e}");
                return Err(e);
            }
        }

        #[cfg(unix)]
        if let Some(handle) = unix_task
            && let Ok(Err(e)) = handle.await
        {
            tracing::warn!("Unix domain socket server loop exited with error: {e}");
        }

        tracing::info!("Server shut down gracefully");
        Ok(())
    }

    /// Run the server synchronously, managing a dedicated Tokio runtime if none exists.
    ///
    /// # Errors
    /// Returns an [`io::Error`] if runtime construction or server execution fails.
    pub fn run_sync(&self) -> io::Result<()> {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => tokio::task::block_in_place(|| handle.block_on(self.run())),
            Err(err) => {
                tracing::debug!(
                    "No active Tokio runtime handle found ({err}); spawning dedicated runtime"
                );
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()?;
                rt.block_on(self.run())
            }
        }
    }
}

async fn run_tls_server(
    listener: tokio::net::TcpListener,
    router: axum::Router,
    acceptor: TlsAcceptor,
    read_timeout: std::time::Duration,
    shutdown_rx: watch::Receiver<bool>,
) -> io::Result<()> {
    let mut shutdown_signal = std::pin::pin!(wait_for_shutdown(shutdown_rx));
    let acceptor = Arc::new(acceptor);

    loop {
        tokio::select! {
            () = &mut shutdown_signal => {
                tracing::info!("Shutdown signal received, stopping TLS accept loop");
                break;
            }
            conn_res = listener.accept() => {
                let (tcp_stream, remote_addr) = match conn_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        tracing::warn!("Failed to accept incoming TCP connection: {err}");
                        continue;
                    }
                };

                let conn_acceptor = Arc::clone(&acceptor);
                let conn_router = router
                    .clone()
                    .layer(axum::Extension(axum::extract::ConnectInfo(remote_addr)));

                tokio::spawn(async move {
                    let tls_stream =
                        match tokio::time::timeout(read_timeout, conn_acceptor.accept(tcp_stream))
                            .await
                        {
                            Ok(Ok(tls)) => tls,
                            Ok(Err(err)) => {
                                tracing::debug!(addr = %remote_addr, "TLS handshake failed: {err}");
                                return;
                            }
                            Err(elapsed) => {
                                tracing::debug!(
                                    addr = %remote_addr,
                                    timeout = ?read_timeout,
                                    "TLS handshake timed out ({elapsed})"
                                );
                                return;
                            }
                        };

                    let io = hyper_util::rt::TokioIo::new(tls_stream);
                    let service = hyper_util::service::TowerToHyperService::new(conn_router);
                    let auto_builder = hyper_util::server::conn::auto::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    );

                    if let Err(err) = auto_builder.serve_connection_with_upgrades(io, service).await {
                        tracing::debug!(addr = %remote_addr, "TLS connection terminated: {err}");
                    }
                });
            }
        }
    }

    Ok(())
}

/// Convenience entry point running the server with given configuration and backend.
///
/// # Errors
/// Returns an [`io::Error`] if socket binding or runtime execution fails.
pub fn run(config: ServeConfig, backend: Arc<dyn InferenceBackend>) -> io::Result<()> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let server = Server::bind(&bind_addr, backend, config)?;
    server.run_sync()
}

/// Bind and run the server synchronously with a pre-constructed per-instance [`crate::api::webhooks::WebhookHub`] (`B-08`).
///
/// # Errors
/// Returns an [`io::Error`] if socket binding or runtime execution fails.
pub fn run_with_webhook_hub(
    config: ServeConfig,
    backend: Arc<dyn InferenceBackend>,
    webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
) -> io::Result<()> {
    run_with_webhook_hub_and_trajectory_store(
        config,
        backend,
        webhook_hub,
        TrajectoryStoreAttachment::NotAttached,
    )
}

/// Optional server-side multimodal and persistence attachments mounted during server startup (`L208.B`).
#[derive(Debug, Default)]
pub struct ServeServerAttachments {
    /// Optional mounted TTS / speech codec (`--tts-model`).
    pub tts_codec: Option<crate::multimodal_loaders::LoadedTtsCodec>,
    /// Optional mounted image generator or VQ decoder (`--image-model`).
    pub image_model: Option<crate::multimodal_loaders::LoadedImageModel>,
}

fn bind_server_with_attachments(
    config: ServeConfig,
    backend: Arc<dyn InferenceBackend>,
    webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
    trajectory_store: TrajectoryStoreAttachment,
    attachments: ServeServerAttachments,
) -> io::Result<Server> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let mut server =
        Server::bind_with_trajectory_store(&bind_addr, backend, config, trajectory_store)?;
    let mut next_state = AppState::new(
        Arc::clone(&server.state.backend),
        server.state.config.clone(),
    )
    .with_webhook_hub(webhook_hub);
    if let TrajectoryStoreAttachment::Attached(ref app) = server.state.trajectory_store {
        next_state = next_state.with_trajectory_store(Arc::clone(app));
    }
    if let Some(tts_codec) = attachments.tts_codec {
        next_state = next_state.with_loaded_tts_codec(tts_codec);
    }
    if let Some(image_model) = attachments.image_model {
        next_state = next_state.with_loaded_image_model(image_model);
    }
    server.state = Arc::new(next_state);
    server.tenant_controller = Arc::new(TenantQuotaController::from_state(&server.state));
    Ok(server)
}

/// Bind and run the server synchronously with both a per-instance [`crate::api::webhooks::WebhookHub`]
/// and an explicit [`TrajectoryStoreAttachment`] (`L131.A.1`).
///
/// # Errors
/// Returns an [`io::Error`] if socket binding or runtime execution fails.
pub fn run_with_webhook_hub_and_trajectory_store(
    config: ServeConfig,
    backend: Arc<dyn InferenceBackend>,
    webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
    trajectory_store: TrajectoryStoreAttachment,
) -> io::Result<()> {
    let server = bind_server_with_attachments(
        config,
        backend,
        webhook_hub,
        trajectory_store,
        ServeServerAttachments::default(),
    )?;
    server.run_sync()
}

/// Bind and run the server asynchronously on the caller's active Tokio runtime with both a
/// [`crate::api::webhooks::WebhookHub`] and a [`TrajectoryStoreAttachment`] (`L131.A.1`).
///
/// # Errors
/// Returns an [`io::Error`] if socket binding or server execution fails.
pub async fn run_with_webhook_hub_and_trajectory_store_async(
    config: ServeConfig,
    backend: Arc<dyn InferenceBackend>,
    webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
    trajectory_store: TrajectoryStoreAttachment,
) -> io::Result<()> {
    run_with_attachments_async(
        config,
        backend,
        webhook_hub,
        trajectory_store,
        ServeServerAttachments::default(),
    )
    .await
}

/// Bind and run the server asynchronously with webhook hub, trajectory store, and optional
/// multimodal TTS/image codec attachments (`--tts-model`, `--image-model`, `L208.B`).
///
/// # Errors
/// Returns an [`io::Error`] if socket binding or server execution fails.
pub async fn run_with_attachments_async(
    config: ServeConfig,
    backend: Arc<dyn InferenceBackend>,
    webhook_hub: Arc<crate::api::webhooks::WebhookHub>,
    trajectory_store: TrajectoryStoreAttachment,
    attachments: ServeServerAttachments,
) -> io::Result<()> {
    let server =
        bind_server_with_attachments(config, backend, webhook_hub, trajectory_store, attachments)?;
    server.run().await
}

async fn wait_for_shutdown(mut shutdown_rx: watch::Receiver<bool>) {
    let ctrl_c = async {
        match tokio::signal::ctrl_c().await {
            Ok(()) => tracing::info!("Received SIGINT (Ctrl+C), initiating graceful shutdown"),
            Err(e) => tracing::error!("Failed to register SIGINT handler: {e}"),
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
                tracing::info!("Received SIGTERM, initiating graceful shutdown");
            }
            Err(e) => {
                tracing::error!("Failed to register SIGTERM handler: {e}");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    let watch_signal = async {
        match shutdown_rx.wait_for(|&val| val).await {
            Ok(_) => tracing::info!("Programmatic shutdown signaled, initiating graceful shutdown"),
            Err(e) => tracing::debug!("Shutdown watch channel closed: {e}"),
        }
    };

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
        () = watch_signal => {},
    }
}

/// Run the Unix domain socket server loop with graceful shutdown monitoring.
///
/// # Errors
/// Returns an [`io::Error`] if an unrecoverable accept loop or socket error occurs.
#[cfg(unix)]
pub async fn run_unix_server(
    listener: tokio::net::UnixListener,
    router: axum::Router,
    shutdown_rx: watch::Receiver<bool>,
) -> io::Result<()> {
    let expected_uid = crate::endpoint::current_effective_uid();
    let mut shutdown_signal = std::pin::pin!(wait_for_shutdown(shutdown_rx));

    loop {
        tokio::select! {
            () = &mut shutdown_signal => {
                tracing::info!("Shutdown signal received, stopping Unix domain socket accept loop");
                break;
            }
            conn_res = listener.accept() => {
                let (unix_stream, _peer_addr) = match conn_res {
                    Ok(pair) => pair,
                    Err(err) => {
                        tracing::warn!("Failed to accept incoming Unix domain socket connection: {err}");
                        continue;
                    }
                };

                match unix_stream.peer_cred() {
                    Ok(cred) if cred.uid() == expected_uid => {}
                    Ok(cred) => {
                        tracing::warn!(
                            peer_uid = cred.uid(),
                            expected_uid,
                            "Rejected Unix domain socket connection from mismatched peer UID"
                        );
                        continue;
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "Failed verifying SO_PEERCRED on Unix domain socket; rejecting connection"
                        );
                        continue;
                    }
                }

                let conn_router = router.clone();
                tokio::spawn(async move {
                    let io = hyper_util::rt::TokioIo::new(unix_stream);
                    let service = hyper_util::service::TowerToHyperService::new(conn_router);
                    let auto_builder = hyper_util::server::conn::auto::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    );
                    if let Err(err) = auto_builder.serve_connection_with_upgrades(io, service).await {
                        tracing::debug!("Unix domain socket connection terminated: {err}");
                    }
                });
            }
        }
    }

    Ok(())
}

impl Drop for Server {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(ref sock_path) = self.unix_socket_path {
            cleanup_bound_socket_file(sock_path);
        }
    }
}
