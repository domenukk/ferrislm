//! Fallback stubs for `SSHv2` operations on `wasm32-unknown-unknown` where raw TCP sockets
//! and OpenSSH binaries are unavailable.

use std::{collections::BTreeMap, net::SocketAddr};

use crate::{engine::VcsError, ssh::SshGitRemoteUrl, ssh_transport::SshTransportError};

/// Verifies the server's `ssh-ed25519` signature on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`SshTransportError::InvalidHostKeySignature`] on `wasm32`.
pub fn verify_ssh_host_key_signature(
    _host_key_blob: &[u8],
    _exchange_hash: &[u8; 32],
    _host_sig_blob: &[u8],
) -> Result<[u8; 32], SshTransportError> {
    Err(SshTransportError::InvalidHostKeySignature {
        detail: "SSH host key signature verification is not supported on wasm32".to_owned(),
    })
}

/// Clones a remote Git repository over SSH on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn clone_via_in_process_pure_rust_ssh(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    clone_via_in_process_pure_rust_ssh_verified(remote, private_key_pem, None)
}

/// Clones a remote Git repository over SSH with an optional pinned host key on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn clone_via_in_process_pure_rust_ssh_verified(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    expected_host_pubkey: Option<[u8; 32]>,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    clone_via_in_process_pure_rust_ssh_verified_with_alt_pin(
        remote,
        private_key_pem,
        expected_host_pubkey,
        None,
    )
}

/// Clones a remote Git repository over SSH with optional primary and `:443` fallback host pins on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn clone_via_in_process_pure_rust_ssh_verified_with_alt_pin(
    _remote: &SshGitRemoteUrl,
    _private_key_pem: &str,
    _expected_host_pubkey: Option<[u8; 32]>,
    _alt_pin: Option<[u8; 32]>,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "In-process SSH is not supported on wasm32; use HTTPS Smart-HTTP".to_owned(),
    })
}

/// Pushes a Git repository over SSH on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn push_via_in_process_pure_rust_ssh(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<String, VcsError> {
    push_via_in_process_pure_rust_ssh_verified(remote, private_key_pem, None, files, commit_message)
}

/// Pushes a Git repository over SSH with an optional pinned host key on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn push_via_in_process_pure_rust_ssh_verified(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    expected_host_pubkey: Option<[u8; 32]>,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<String, VcsError> {
    push_via_in_process_pure_rust_ssh_verified_with_alt_pin(
        remote,
        private_key_pem,
        expected_host_pubkey,
        None,
        files,
        commit_message,
    )
}

/// Pushes a Git repository over SSH with optional primary and `:443` fallback host pins on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn push_via_in_process_pure_rust_ssh_verified_with_alt_pin(
    _remote: &SshGitRemoteUrl,
    _private_key_pem: &str,
    _expected_host_pubkey: Option<[u8; 32]>,
    _alt_pin: Option<[u8; 32]>,
    _files: &BTreeMap<String, Vec<u8>>,
    _commit_message: &str,
) -> Result<String, VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "In-process SSH push is not supported on wasm32; use HTTPS Smart-HTTP".to_owned(),
    })
}

/// Spawns a loopback SSH Git receive-pack server on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn spawn_loopback_ssh_git_receive_pack_server(
    _authorized_client_pubkey: [u8; 32],
    _initial_files: BTreeMap<String, Vec<u8>>,
) -> Result<(SocketAddr, crate::ssh_transport::SharedRemoteFileState), VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "SSH loopback server is not supported on wasm32".to_owned(),
    })
}

/// Spawns a loopback SSH Git server on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn spawn_loopback_ssh_git_upload_pack_server(
    _authorized_client_pubkey: [u8; 32],
    _repo_files: &BTreeMap<String, Vec<u8>>,
) -> Result<SocketAddr, VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "SSH loopback server is not supported on wasm32".to_owned(),
    })
}

/// Spawns a loopback SSH Git server with tampered host signature on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
pub fn spawn_loopback_ssh_git_upload_pack_server_with_tampered_host_sig(
    _authorized_client_pubkey: [u8; 32],
    _repo_files: &BTreeMap<String, Vec<u8>>,
) -> Result<SocketAddr, VcsError> {
    Err(VcsError::InvalidOperation {
        detail: "SSH loopback server is not supported on wasm32".to_owned(),
    })
}
