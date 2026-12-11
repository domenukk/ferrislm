//! Pure-Rust in-sandbox `SSHv2` transport (`curve25519-sha256` + `aes128-gcm@openssh.com` + `ssh-ed25519`),
//! Git Smart-Protocol (`git-upload-pack` `pkt-line`), and `PACKv2` zlib packfile unpacker.
//!
//! Why this exists:
//! - On **Mobile (iOS / Android)**, the app runs inside a strict OS sandbox where spawning
//!   `/usr/bin/git` or `/usr/bin/ssh` (`std::process::Command`) is prohibited or absent.
//!   All SSH handshakes, Ed25519 challenge signatures, `git-upload-pack` ref negotiations,
//!   and `PACKv2` object inflation must happen **100% in-process in Rust** over a TCP socket
//!   while keeping the private key exclusively in RAM inside `SshKeyVault`.
//! - On **Desktop (Linux / macOS / Windows)**, users can configure [`GitSshTransportMode`] to
//!   choose between:
//!   1. [`GitSshTransportMode::InProcessPureRustSsh`] (in-sandbox pure-Rust `SSHv2` client, zero
//!      temp files on disk, zero subprocesses), or
//!   2. [`GitSshTransportMode::SystemSshBroker`] (host `ssh` / `SSH_AUTH_SOCK` hardware agent
//!      for `YubiKey` / 1Password / `~/.ssh/config` `ProxyJump` setups).
//! - On **Web (`wasm32` / Browser)**, raw TCP port 22 (`ssh://`) is blocked by browser sandbox
//!   rules; [`GitSshTransportMode::HttpsSmartGitFallback`] automatically rewrites
//!   `git@host:owner/repo.git` to `https://host/owner/repo.git` and speaks the Git Smart-HTTP
//!   (`application/x-git-upload-pack-result` + `PACKv2`) protocol.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

/// Shared in-memory remote file tree state updated by loopback Smart-HTTP and `SSHv2` servers.
pub type SharedRemoteFileState = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

pub use crate::ssh_transport_pack::{
    build_packv2_from_files, build_smart_http_info_refs_advertisement,
    build_smart_http_upload_pack_request, derive_ed25519_public_key_from_seed,
    extract_ed25519_seed_and_pubkey_from_openssh_pem, negotiate_smart_http_clone,
    parse_smart_http_info_refs, push_via_smart_http, spawn_loopback_smart_http_git_server,
    unpack_git_packv2_to_files,
};
use crate::{engine::VcsError, ssh::SshGitRemoteUrl};

/// Typed errors returned during pure-Rust `SSHv2` key exchange, host-key verification, and framing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum SshTransportError {
    /// Server presented an unsupported host key algorithm (expected `ssh-ed25519`).
    #[error("unsupported SSHv2 host key algorithm: '{algorithm}' (expected 'ssh-ed25519')")]
    UnsupportedHostKeyAlgorithm {
        /// Algorithm string from `K_S`.
        algorithm: String,
    },
    /// Server `K_S` host key blob is truncated or malformed.
    #[error("malformed SSHv2 host key blob (K_S): {detail}")]
    MalformedHostKeyBlob {
        /// Diagnostic detail.
        detail: String,
    },
    /// Server `_host_sig` signature blob is truncated or malformed.
    #[error("malformed SSHv2 server signature blob: {detail}")]
    MalformedHostSignature {
        /// Diagnostic detail.
        detail: String,
    },
    /// Server Ed25519 signature over the exchange hash `H` failed cryptographic verification.
    #[error("invalid SSHv2 host key Ed25519 signature over exchange hash H: {detail}")]
    InvalidHostKeySignature {
        /// Diagnostic detail.
        detail: String,
    },
    /// Server host key is not registered in `SshKeyVault` or system `known_hosts`.
    #[error("SSHv2 host key verification failed: unknown host '{host}' not in known_hosts")]
    UnknownHostKey {
        /// Remote hostname / port.
        host: String,
    },
    /// Server presented a host key that does not match the pinned `known_hosts` entry (MITM).
    #[error(
        "REMOTE HOST IDENTIFICATION HAS CHANGED for '{host}': host key mismatch against known_hosts"
    )]
    HostKeyMismatch {
        /// Remote hostname / port.
        host: String,
    },
    /// Transport protocol violation during `git-upload-pack` or Smart-HTTP negotiation.
    #[error("SSH/Smart-HTTP transport protocol error: {detail}")]
    ProtocolError {
        /// Diagnostic detail.
        detail: String,
    },
}

impl From<SshTransportError> for VcsError {
    fn from(err: SshTransportError) -> Self {
        Self::InvalidOperation {
            detail: err.to_string(),
        }
    }
}

pub use flm_box::GitSshTransportMode;

/// Returns the deterministic 32-byte Ed25519 host public key used by the in-process loopback
/// `SSHv2` test server (`[0x42u8; 32]` seed) so tests can explicitly pin it in `SshKeyVault`.
///
/// # Errors
///
/// Returns [`VcsError`] if Ed25519 key derivation fails.
pub fn loopback_sshd_test_host_pubkey() -> Result<[u8; 32], VcsError> {
    derive_ed25519_public_key_from_seed(&[0x42u8; 32])
}

/// Vault-pinned Ed25519 server public keys for the primary SSH endpoint and optional `:443` fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SshHostKeyPins {
    /// Vault-pinned Ed25519 host key for `(remote.host, remote.port)`.
    pub primary: Option<[u8; 32]>,
    /// Vault-pinned Ed25519 host key for `[ssh.github.com]:443` fallback when `github.com:22` is unreachable.
    pub alt_fallback_443: Option<[u8; 32]>,
}

/// Extension trait routing SSH/Smart-HTTP repository clones according to [`GitSshTransportMode`].
pub trait GitSshTransportRouter {
    /// Routes an SSH repository clone request according to the configured transport mode.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the chosen transport fails authentication or network I/O.
    fn route_clone<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        system_broker_fn: F,
    ) -> Result<Option<BTreeMap<String, Vec<u8>>>, VcsError>
    where
        F: FnOnce(&SshGitRemoteUrl, &[u8]) -> Result<BTreeMap<String, Vec<u8>>, VcsError>;

    /// Routes an SSH repository clone request with optional vault-pinned host Ed25519 public keys.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if host-key verification, authentication, or network I/O fails.
    fn route_clone_verified<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        host_pins: SshHostKeyPins,
        system_broker_fn: F,
    ) -> Result<Option<BTreeMap<String, Vec<u8>>>, VcsError>
    where
        F: FnOnce(&SshGitRemoteUrl, &[u8]) -> Result<BTreeMap<String, Vec<u8>>, VcsError>;

    /// Routes an SSH repository push (`git-receive-pack`) request according to the configured transport mode.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if the chosen transport fails authentication or remote push verification.
    fn route_push<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        files: &BTreeMap<String, Vec<u8>>,
        commit_message: &str,
        system_broker_fn: F,
    ) -> Result<(), VcsError>
    where
        F: FnOnce(
            &SshGitRemoteUrl,
            &[u8],
            &BTreeMap<String, Vec<u8>>,
            &str,
        ) -> Result<(), VcsError>;

    /// Routes an SSH repository push (`git-receive-pack`) request with optional vault-pinned host keys.
    ///
    /// # Errors
    ///
    /// Returns [`VcsError`] if host-key verification, authentication, or remote push verification fails.
    fn route_push_verified<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        host_pins: SshHostKeyPins,
        files: &BTreeMap<String, Vec<u8>>,
        commit_message: &str,
        system_broker_fn: F,
    ) -> Result<(), VcsError>
    where
        F: FnOnce(
            &SshGitRemoteUrl,
            &[u8],
            &BTreeMap<String, Vec<u8>>,
            &str,
        ) -> Result<(), VcsError>;
}

impl GitSshTransportRouter for GitSshTransportMode {
    fn route_clone<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        system_broker_fn: F,
    ) -> Result<Option<BTreeMap<String, Vec<u8>>>, VcsError>
    where
        F: FnOnce(&SshGitRemoteUrl, &[u8]) -> Result<BTreeMap<String, Vec<u8>>, VcsError>,
    {
        self.route_clone_verified(
            remote,
            pem_bytes,
            SshHostKeyPins::default(),
            system_broker_fn,
        )
    }

    fn route_clone_verified<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        host_pins: SshHostKeyPins,
        system_broker_fn: F,
    ) -> Result<Option<BTreeMap<String, Vec<u8>>>, VcsError>
    where
        F: FnOnce(&SshGitRemoteUrl, &[u8]) -> Result<BTreeMap<String, Vec<u8>>, VcsError>,
    {
        if std::env::var_os("FLM_DISABLE_NETWORK_SSH_CLONE").is_some() {
            return Ok(None);
        }
        let effective = self.resolve_for_current_platform(!pem_bytes.is_empty());
        match effective {
            Self::InProcessPureRustSsh | Self::AutoPlatformDefault => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let pem_str = std::str::from_utf8(pem_bytes).map_err(|err| {
                        VcsError::InvalidOperation {
                            detail: format!("Invalid UTF-8 in SSH private key PEM: {err}"),
                        }
                    })?;
                    let files = clone_via_in_process_pure_rust_ssh_verified_with_alt_pin(
                        remote,
                        pem_str,
                        host_pins.primary,
                        host_pins.alt_fallback_443,
                    )?;
                    Ok(Some(files))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if host_pins.primary.is_some() || host_pins.alt_fallback_443.is_some() {
                        tracing::debug!(
                            "SSH host key pins ignored on wasm32 smart-HTTP clone fallback"
                        );
                    }
                    let smart_url = remote.to_smart_http_url();
                    let files = negotiate_smart_http_clone(&smart_url, None)?;
                    Ok(Some(files))
                }
            }
            Self::SystemSshBroker => {
                if !Self::is_system_ssh_supported_on_platform() {
                    return Err(VcsError::InvalidOperation {
                        detail: "SystemSshBroker is not supported on mobile/web sandboxes; use InProcessPureRustSsh".to_owned(),
                    });
                }
                let files = system_broker_fn(remote, pem_bytes)?;
                if files.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(files))
                }
            }
            Self::HttpsSmartGitFallback => {
                let smart_url = remote.to_smart_http_url();
                let files = negotiate_smart_http_clone(&smart_url, None)?;
                Ok(Some(files))
            }
        }
    }

    fn route_push<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        files: &BTreeMap<String, Vec<u8>>,
        commit_message: &str,
        system_broker_fn: F,
    ) -> Result<(), VcsError>
    where
        F: FnOnce(
            &SshGitRemoteUrl,
            &[u8],
            &BTreeMap<String, Vec<u8>>,
            &str,
        ) -> Result<(), VcsError>,
    {
        self.route_push_verified(
            remote,
            pem_bytes,
            SshHostKeyPins::default(),
            files,
            commit_message,
            system_broker_fn,
        )
    }

    fn route_push_verified<F>(
        self,
        remote: &SshGitRemoteUrl,
        pem_bytes: &[u8],
        host_pins: SshHostKeyPins,
        files: &BTreeMap<String, Vec<u8>>,
        commit_message: &str,
        system_broker_fn: F,
    ) -> Result<(), VcsError>
    where
        F: FnOnce(
            &SshGitRemoteUrl,
            &[u8],
            &BTreeMap<String, Vec<u8>>,
            &str,
        ) -> Result<(), VcsError>,
    {
        let effective = self.resolve_for_current_platform(!pem_bytes.is_empty());
        match effective {
            Self::InProcessPureRustSsh | Self::AutoPlatformDefault => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let pem_str = std::str::from_utf8(pem_bytes).map_err(|err| {
                        VcsError::InvalidOperation {
                            detail: format!("Invalid UTF-8 in SSH private key PEM: {err}"),
                        }
                    })?;
                    let _sha = push_via_in_process_pure_rust_ssh_verified_with_alt_pin(
                        remote,
                        pem_str,
                        host_pins.primary,
                        host_pins.alt_fallback_443,
                        files,
                        commit_message,
                    )?;
                    Ok(())
                }
                #[cfg(target_arch = "wasm32")]
                {
                    if host_pins.primary.is_some() || host_pins.alt_fallback_443.is_some() {
                        tracing::debug!(
                            "SSH host key pins ignored on wasm32 smart-HTTP push fallback"
                        );
                    }
                    let smart_url = remote.to_smart_http_url();
                    let _sha = push_via_smart_http(&smart_url, files, commit_message)?;
                    Ok(())
                }
            }
            Self::SystemSshBroker => {
                if !Self::is_system_ssh_supported_on_platform() {
                    return Err(VcsError::InvalidOperation {
                        detail: "SystemSshBroker is not supported on mobile/web sandboxes; use InProcessPureRustSsh".to_owned(),
                    });
                }
                system_broker_fn(remote, pem_bytes, files, commit_message)
            }
            Self::HttpsSmartGitFallback => {
                let smart_url = remote.to_smart_http_url();
                let _sha = push_via_smart_http(&smart_url, files, commit_message)?;
                Ok(())
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod ssh_transport_native;
#[cfg(not(target_arch = "wasm32"))]
pub use ssh_transport_native::*;

#[cfg(target_arch = "wasm32")]
mod ssh_transport_wasm;
#[cfg(target_arch = "wasm32")]
pub use ssh_transport_wasm::*;
