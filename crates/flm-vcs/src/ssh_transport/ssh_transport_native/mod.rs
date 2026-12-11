//! Native `SSHv2` transport implementation using raw TCP streams and `ring`.

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::TcpStream,
    time::Duration,
};

use aes_gcm::{
    Aes128Gcm, Nonce, Tag,
    aead::{AeadInOut, KeyInit},
};
use ring::{
    agreement::{EphemeralPrivateKey, UnparsedPublicKey, X25519},
    rand::SystemRandom,
    signature::{ED25519, Ed25519KeyPair},
};
use zeroize::Zeroize as _;

use crate::{
    engine::VcsError,
    ssh::SshGitRemoteUrl,
    ssh_transport::SshTransportError,
    ssh_transport_pack::{
        build_ed25519_pub_wire, build_packv2_from_files,
        extract_ed25519_seed_and_pubkey_from_openssh_pem, find_subslice, hex_sha1, io_err,
        parse_first_pkt_line_sha1, read_wire_bytes, unpack_git_packv2_to_files, write_wire_bytes,
    },
};
pub(crate) const SSH_CLIENT_BANNER: &[u8] = crate::SSH_CLIENT_BANNER_STR.as_bytes();
pub(crate) const SSH_MSG_KEXINIT: u8 = 20;
pub(crate) const SSH_MSG_NEWKEYS: u8 = 21;
pub(crate) const SSH_MSG_KEX_ECDH_INIT: u8 = 30;
pub(crate) const SSH_MSG_KEX_ECDH_REPLY: u8 = 31;
pub(crate) const SSH_MSG_SERVICE_REQUEST: u8 = 5;
pub(crate) const SSH_MSG_SERVICE_ACCEPT: u8 = 6;
pub(crate) const SSH_MSG_USERAUTH_REQUEST: u8 = 50;
pub(crate) const SSH_MSG_USERAUTH_FAILURE: u8 = 51;
pub(crate) const SSH_MSG_USERAUTH_SUCCESS: u8 = 52;
pub(crate) const SSH_MSG_DISCONNECT: u8 = 1;
pub(crate) const SSH_MSG_CHANNEL_OPEN: u8 = 90;
pub(crate) const SSH_MSG_CHANNEL_OPEN_CONFIRMATION: u8 = 91;
pub(crate) const SSH_MSG_CHANNEL_DATA: u8 = 94;
pub(crate) const SSH_MSG_CHANNEL_EOF: u8 = 96;
pub(crate) const SSH_MSG_CHANNEL_CLOSE: u8 = 97;
pub(crate) const SSH_MSG_CHANNEL_REQUEST: u8 = 98;
pub(crate) const SSH_MSG_CHANNEL_SUCCESS: u8 = 99;
pub(crate) const SSH_MSG_CHANNEL_FAILURE: u8 = 100;
const MAX_SSH_ADV_STREAM_BYTES: usize = 4 * 1024 * 1024;
const MAX_SSH_PACK_CHANNEL_BYTES: usize = 128 * 1024 * 1024;
const MAX_SSH_STATUS_REPLY_BYTES: usize = 1024 * 1024;

fn append_bounded_ssh_channel_chunk(
    acc: &mut Vec<u8>,
    chunk: &[u8],
    max_bytes: usize,
    label: &str,
) -> Result<(), VcsError> {
    let next_len = acc
        .len()
        .checked_add(chunk.len())
        .filter(|&sum| sum <= max_bytes)
        .ok_or_else(|| SshTransportError::ProtocolError {
            detail: format!("SSH {label} stream exceeds max {max_bytes} bytes"),
        })?;
    acc.reserve(next_len.saturating_sub(acc.len()));
    acc.extend_from_slice(chunk);
    Ok(())
}

/// Verifies the server's `ssh-ed25519` signature (`host_sig_blob`) over the `SSHv2` exchange hash `H`
/// (`exchange_hash`) using the 32-byte Ed25519 public key embedded in `host_key_blob` (`K_S`).
///
/// # Errors
///
/// Returns [`SshTransportError`] if `host_key_blob` or `host_sig_blob` is malformed, uses an
/// unsupported algorithm, or fails Ed25519 signature verification over `exchange_hash`.
pub fn verify_ssh_host_key_signature(
    host_key_blob: &[u8],
    exchange_hash: &[u8; 32],
    host_sig_blob: &[u8],
) -> Result<[u8; 32], SshTransportError> {
    let mut kcur = 0usize;
    let key_algo = read_wire_bytes(host_key_blob, &mut kcur).ok_or_else(|| {
        SshTransportError::MalformedHostKeyBlob {
            detail: "missing key type string in K_S".to_owned(),
        }
    })?;
    if key_algo != b"ssh-ed25519" {
        return Err(SshTransportError::UnsupportedHostKeyAlgorithm {
            algorithm: String::from_utf8_lossy(key_algo).into_owned(),
        });
    }
    let pub_bytes = read_wire_bytes(host_key_blob, &mut kcur).ok_or_else(|| {
        SshTransportError::MalformedHostKeyBlob {
            detail: "missing 32-byte Ed25519 public key in K_S".to_owned(),
        }
    })?;
    if pub_bytes.len() != 32 {
        return Err(SshTransportError::MalformedHostKeyBlob {
            detail: format!(
                "expected 32-byte Ed25519 public key, got {} bytes",
                pub_bytes.len()
            ),
        });
    }

    let mut scur = 0usize;
    let sig_algo = read_wire_bytes(host_sig_blob, &mut scur).ok_or_else(|| {
        SshTransportError::MalformedHostSignature {
            detail: "missing signature algorithm in KEX_ECDH_REPLY signature".to_owned(),
        }
    })?;
    if sig_algo != b"ssh-ed25519" {
        return Err(SshTransportError::MalformedHostSignature {
            detail: format!(
                "expected 'ssh-ed25519' signature algorithm, got '{}'",
                String::from_utf8_lossy(sig_algo)
            ),
        });
    }
    let sig_bytes = read_wire_bytes(host_sig_blob, &mut scur).ok_or_else(|| {
        SshTransportError::MalformedHostSignature {
            detail: "missing 64-byte Ed25519 signature payload".to_owned(),
        }
    })?;
    if sig_bytes.len() != 64 {
        return Err(SshTransportError::MalformedHostSignature {
            detail: format!(
                "expected 64-byte Ed25519 signature, got {} bytes",
                sig_bytes.len()
            ),
        });
    }

    ring::signature::UnparsedPublicKey::new(&ED25519, pub_bytes)
        .verify(exchange_hash, sig_bytes)
        .map_err(|err| SshTransportError::InvalidHostKeySignature {
            detail: format!("Ed25519 signature verification over exchange hash H failed: {err}"),
        })?;

    let mut out_pub = [0u8; 32];
    out_pub.copy_from_slice(pub_bytes);
    Ok(out_pub)
}

mod known_hosts;
use self::known_hosts::verify_known_host_ed25519;

fn perform_ssh_kex_handshake(
    stream: &mut TcpStream,
    addr_str: &str,
    connected_host: &str,
    connected_port: u16,
    expected_host_pubkey: Option<[u8; 32]>,
) -> Result<([u8; 32], SshAes128GcmTransport), VcsError> {
    stream
        .write_all(&[SSH_CLIENT_BANNER, b"\r\n"].concat())
        .map_err(|e| io_err(addr_str, &e))?;
    let server_banner = read_ssh_banner_line(stream).map_err(|e| io_err(addr_str, &e))?;

    let rng = SystemRandom::new();
    let client_kexinit_payload = build_kexinit_payload(&rng)?;
    write_unencrypted_ssh_packet(stream, &client_kexinit_payload, 0)
        .map_err(|e| io_err(addr_str, &e))?;
    let server_kexinit_payload =
        read_unencrypted_ssh_packet(stream).map_err(|e| io_err(addr_str, &e))?;
    if server_kexinit_payload.first().copied() != Some(SSH_MSG_KEXINIT) {
        return Err(VcsError::InvalidOperation {
            detail: "SSHv2 server did not send SSH_MSG_KEXINIT".to_owned(),
        });
    }

    let client_eph_priv =
        EphemeralPrivateKey::generate(&X25519, &rng).map_err(|err| VcsError::InvalidOperation {
            detail: format!("Failed generating ephemeral X25519 key: {err}"),
        })?;
    let client_eph_pub =
        client_eph_priv
            .compute_public_key()
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("Failed computing ephemeral X25519 public key: {err}"),
            })?;

    let mut ecdh_init = Vec::with_capacity(37);
    ecdh_init.push(SSH_MSG_KEX_ECDH_INIT);
    write_wire_bytes(&mut ecdh_init, client_eph_pub.as_ref());
    write_unencrypted_ssh_packet(stream, &ecdh_init, 1).map_err(|e| io_err(addr_str, &e))?;

    let ecdh_reply = read_unencrypted_ssh_packet(stream).map_err(|e| io_err(addr_str, &e))?;
    if ecdh_reply.first().copied() != Some(SSH_MSG_KEX_ECDH_REPLY) {
        return Err(VcsError::InvalidOperation {
            detail: "SSHv2 server did not respond with SSH_MSG_KEX_ECDH_REPLY".to_owned(),
        });
    }
    let mut rcur = 1usize;
    let host_key_blob =
        read_wire_bytes(&ecdh_reply, &mut rcur).ok_or_else(|| VcsError::InvalidOperation {
            detail: "Malformed KEX_ECDH_REPLY host_key_blob".to_owned(),
        })?;
    let server_eph_pub =
        read_wire_bytes(&ecdh_reply, &mut rcur).ok_or_else(|| VcsError::InvalidOperation {
            detail: "Malformed KEX_ECDH_REPLY Q_S".to_owned(),
        })?;
    let host_sig_blob =
        read_wire_bytes(&ecdh_reply, &mut rcur).ok_or_else(|| VcsError::InvalidOperation {
            detail: "Malformed KEX_ECDH_REPLY signature".to_owned(),
        })?;

    let shared_secret_mpint = zeroize::Zeroizing::new(
        ring::agreement::agree_ephemeral(
            client_eph_priv,
            &UnparsedPublicKey::new(&X25519, server_eph_pub),
            encode_ssh_mpint,
        )
        .map_err(|err| VcsError::InvalidOperation {
            detail: format!("X25519 ECDH key agreement failed: {err}"),
        })?,
    );

    let exchange_hash = compute_exchange_hash(&ExchangeHashInputs {
        v_c: SSH_CLIENT_BANNER,
        v_s: server_banner.as_bytes(),
        i_c: &client_kexinit_payload,
        i_s: &server_kexinit_payload,
        k_s: host_key_blob,
        q_c: client_eph_pub.as_ref(),
        q_s: server_eph_pub,
        k_mpint: &shared_secret_mpint,
    });
    let verified_host_pubkey =
        verify_ssh_host_key_signature(host_key_blob, &exchange_hash, host_sig_blob)?;
    verify_known_host_ed25519(
        connected_host,
        connected_port,
        &verified_host_pubkey,
        expected_host_pubkey,
    )?;
    tracing::debug!(
        pubkey_len = verified_host_pubkey.len(),
        "Verified SSH host key signature and known_hosts pin"
    );
    let session_id = exchange_hash;

    write_unencrypted_ssh_packet(stream, &[SSH_MSG_NEWKEYS], 2)
        .map_err(|e| io_err(addr_str, &e))?;
    let newkeys_reply = read_unencrypted_ssh_packet(stream).map_err(|e| io_err(addr_str, &e))?;
    if newkeys_reply.first().copied() != Some(SSH_MSG_NEWKEYS) {
        return Err(VcsError::InvalidOperation {
            detail: "Expected SSH_MSG_NEWKEYS from server".to_owned(),
        });
    }

    let cipher_state =
        SshAes128GcmTransport::derive(&shared_secret_mpint, &exchange_hash, &session_id);
    Ok((session_id, cipher_state))
}

fn exchange_upload_pack_stream(
    stream: &mut TcpStream,
    cipher_state: &mut SshAes128GcmTransport,
    addr_str: &str,
    recipient_channel: u32,
) -> Result<Vec<u8>, VcsError> {
    let mut channel_stream = Vec::new();
    let head_hex = loop {
        let pkt = cipher_state
            .read_packet(stream)
            .map_err(|e| io_err(addr_str, &e))?;
        match pkt.first().copied() {
            Some(SSH_MSG_CHANNEL_DATA) if pkt.len() >= 9 => {
                let mut dcur = 5usize;
                if let Some(chunk) = read_wire_bytes(&pkt, &mut dcur) {
                    append_bounded_ssh_channel_chunk(
                        &mut channel_stream,
                        chunk,
                        MAX_SSH_ADV_STREAM_BYTES,
                        "git-upload-pack ref advertisement",
                    )?;
                    if find_subslice(&channel_stream, b"0000").is_some()
                        && let Some(sha_hex) = parse_first_pkt_line_sha1(&channel_stream)
                    {
                        break sha_hex;
                    }
                }
            }
            Some(
                SSH_MSG_CHANNEL_EOF
                | SSH_MSG_CHANNEL_CLOSE
                | SSH_MSG_CHANNEL_FAILURE
                | SSH_MSG_DISCONNECT,
            ) => {
                return Err(SshTransportError::ProtocolError {
                    detail: "SSH git-upload-pack channel closed without valid pkt-line ref advertisement".to_owned(),
                }
                .into());
            }
            _ => {}
        }
    };

    let want_line = format!(
        "want {head_hex} ofs-delta {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    let want_pkt = format!("{:04x}{want_line}00000009done\n", want_line.len() + 4);
    let mut data_msg = vec![SSH_MSG_CHANNEL_DATA];
    data_msg.extend_from_slice(&recipient_channel.to_be_bytes());
    write_wire_bytes(&mut data_msg, want_pkt.as_bytes());
    cipher_state
        .write_packet(stream, &data_msg)
        .map_err(|e| io_err(addr_str, &e))?;

    let mut pack_acc = Vec::new();
    loop {
        let pkt = cipher_state
            .read_packet(stream)
            .map_err(|e| io_err(addr_str, &e))?;
        match pkt.first().copied() {
            Some(SSH_MSG_CHANNEL_DATA) if pkt.len() >= 9 => {
                let mut dcur = 5usize;
                if let Some(chunk) = read_wire_bytes(&pkt, &mut dcur) {
                    append_bounded_ssh_channel_chunk(
                        &mut pack_acc,
                        chunk,
                        MAX_SSH_PACK_CHANNEL_BYTES,
                        "git-upload-pack packfile",
                    )?;
                }
            }
            Some(SSH_MSG_CHANNEL_EOF | SSH_MSG_CHANNEL_CLOSE) => break,
            Some(SSH_MSG_DISCONNECT | SSH_MSG_CHANNEL_FAILURE) => {
                return Err(SshTransportError::ProtocolError {
                    detail: "SSH server aborted git-upload-pack stream mid-transfer".to_owned(),
                }
                .into());
            }
            _ => {}
        }
    }
    Ok(pack_acc)
}

const SSH_TCP_CONNECT_TIMEOUT_SECS: u64 = 5;
const SSH_SOCKET_IO_TIMEOUT_SECS: u64 = 12;
const GITHUB_SSH_HOST: &str = "github.com";
const GITHUB_SSH_ALT_HOST: &str = "ssh.github.com";
const DEFAULT_SSH_PORT: u16 = 22;
const GITHUB_SSH_ALT_PORT: u16 = 443;

struct ConnectedSshEndpoint {
    stream: TcpStream,
    addr_str: String,
    host: String,
    port: u16,
}

fn connect_endpoint_with_timeout(host: &str, port: u16) -> Result<ConnectedSshEndpoint, VcsError> {
    use std::net::ToSocketAddrs as _;
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    if flm_config::ssrf::is_ssrf_metadata_hostname(clean_host) {
        return Err(VcsError::InvalidOperation {
            detail: format!("SSHv2 blocked cloud metadata host '{clean_host}' by SSRF policy"),
        });
    }
    let addr_str = if clean_host.contains(':') {
        format!("[{clean_host}]:{port}")
    } else {
        format!("{clean_host}:{port}")
    };
    let addrs: Vec<std::net::SocketAddr> = addr_str
        .to_socket_addrs()
        .map_err(|err| {
            VcsError::BoxVfsError(flm_box::BoxError::IoError {
                path: addr_str.clone(),
                detail: format!("Pure-Rust SSHv2 DNS resolution failed: {err}"),
            })
        })?
        .collect();
    for sock_addr in &addrs {
        if flm_config::ssrf::is_ssrf_blocked_ip_ext(&sock_addr.ip(), true, true) {
            return Err(VcsError::InvalidOperation {
                detail: format!(
                    "SSHv2 blocked metadata/link-local/reserved address '{}' for '{clean_host}'",
                    sock_addr.ip()
                ),
            });
        }
    }
    let mut last_err: Option<std::io::Error> = None;
    for sock_addr in addrs {
        match TcpStream::connect_timeout(
            &sock_addr,
            Duration::from_secs(SSH_TCP_CONNECT_TIMEOUT_SECS),
        ) {
            Ok(stream) => {
                return Ok(ConnectedSshEndpoint {
                    stream,
                    addr_str,
                    host: clean_host.to_owned(),
                    port,
                });
            }
            Err(err) => last_err = Some(err),
        }
    }
    let detail = last_err.map_or_else(
        || "Pure-Rust SSHv2 resolved zero socket addresses".to_owned(),
        |err| format!("Pure-Rust SSHv2 TCP connect failed: {err}"),
    );
    Err(VcsError::BoxVfsError(flm_box::BoxError::IoError {
        path: addr_str,
        detail,
    }))
}

fn connect_ssh_tcp_stream(remote: &SshGitRemoteUrl) -> Result<ConnectedSshEndpoint, VcsError> {
    match connect_endpoint_with_timeout(&remote.host, remote.port) {
        Ok(connected) => Ok(connected),
        Err(primary_err)
            if remote.host.eq_ignore_ascii_case(GITHUB_SSH_HOST)
                && remote.port == DEFAULT_SSH_PORT =>
        {
            tracing::debug!(
                error = %primary_err,
                "github.com:22 unreachable; retrying over ssh.github.com:443"
            );
            connect_endpoint_with_timeout(GITHUB_SSH_ALT_HOST, GITHUB_SSH_ALT_PORT)
        }
        Err(primary_err) => Err(primary_err),
    }
}

const ZERO_GIT_SHA1_HEX: &str = "0000000000000000000000000000000000000000";
const SSH_CHANNEL_DATA_CHUNK_BYTES: usize = 16 * 1024;
const GIT_UPLOAD_PACK_SERVICE: &str = "git-upload-pack";
const GIT_RECEIVE_PACK_SERVICE: &str = "git-receive-pack";

struct SshChannelExecTarget<'a> {
    remote: &'a SshGitRemoteUrl,
    addr_str: &'a str,
    service_name: &'a str,
}

/// Executes a 100% pure-Rust in-sandbox `SSHv2` `git-upload-pack` clone over a TCP stream.
///
/// Uses RFC 8731 (`curve25519-sha256`), `aes128-gcm@openssh.com`, `known_hosts` host-key
/// verification, and in-RAM `ssh-ed25519` authentication (`ring::signature::Ed25519KeyPair`).
/// Zero external binaries (`git` / `ssh`) are spawned and zero key files touch the filesystem.
///
/// # Errors
///
/// Returns [`VcsError`] if TCP connection, SSH handshake, `known_hosts` check, Ed25519
/// authentication, or `PACKv2` unpacking fails.
pub fn clone_via_in_process_pure_rust_ssh(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    clone_via_in_process_pure_rust_ssh_verified(remote, private_key_pem, None)
}

pub(crate) fn select_effective_host_pin(
    remote: &SshGitRemoteUrl,
    connected_host: &str,
    connected_port: u16,
    expected_host_pubkey: Option<[u8; 32]>,
    alt_pin: Option<[u8; 32]>,
) -> Option<[u8; 32]> {
    let conn_canon = crate::ssh_url::canonicalize_ssh_host_lower(connected_host);
    let rem_canon = crate::ssh_url::canonicalize_ssh_host_lower(&remote.host);
    if conn_canon == rem_canon && connected_port == remote.port {
        expected_host_pubkey
    } else if rem_canon == GITHUB_SSH_HOST
        && remote.port == DEFAULT_SSH_PORT
        && conn_canon == GITHUB_SSH_ALT_HOST
        && connected_port == GITHUB_SSH_ALT_PORT
    {
        alt_pin
    } else {
        None
    }
}

/// Executes a pure-Rust `SSHv2` `git-upload-pack` clone verifying against an optional vault-pinned
/// 32-byte Ed25519 host public key (or system `known_hosts` when `None`).
///
/// # Errors
///
/// Returns [`VcsError`] if host-key verification, authentication, or `PACKv2` unpacking fails.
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

/// Executes a pure-Rust `SSHv2` `git-upload-pack` clone verifying against an optional primary
/// host pin and optional `[ssh.github.com]:443` fallback host pin.
///
/// # Errors
///
/// Returns [`VcsError`] if host-key verification, authentication, or `PACKv2` unpacking fails.
pub fn clone_via_in_process_pure_rust_ssh_verified_with_alt_pin(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    expected_host_pubkey: Option<[u8; 32]>,
    alt_pin: Option<[u8; 32]>,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    let (mut seed, pubkey) = extract_ed25519_seed_and_pubkey_from_openssh_pem(
        private_key_pem.trim(),
    )
    .ok_or_else(|| VcsError::InvalidOperation {
        detail: "In-process pure-Rust SSHv2 requires an OpenSSH ssh-ed25519 private key".to_owned(),
    })?;
    let kp_res = Ed25519KeyPair::from_seed_and_public_key(&seed, &pubkey);
    seed.zeroize();
    let key_pair = kp_res.map_err(|err| VcsError::InvalidOperation {
        detail: format!("Invalid Ed25519 keypair for in-process SSHv2: {err}"),
    })?;

    let ConnectedSshEndpoint {
        mut stream,
        addr_str,
        host: connected_host,
        port: connected_port,
    } = connect_ssh_tcp_stream(remote)?;
    if let Err(err) = stream.set_read_timeout(Some(Duration::from_secs(SSH_SOCKET_IO_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "Failed setting SSHv2 read timeout");
    }
    if let Err(err) =
        stream.set_write_timeout(Some(Duration::from_secs(SSH_SOCKET_IO_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "Failed setting SSHv2 write timeout");
    }

    let effective_pin = select_effective_host_pin(
        remote,
        &connected_host,
        connected_port,
        expected_host_pubkey,
        alt_pin,
    );
    let (session_id, mut cipher_state) = perform_ssh_kex_handshake(
        &mut stream,
        &addr_str,
        &connected_host,
        connected_port,
        effective_pin,
    )?;
    let target = SshChannelExecTarget {
        remote,
        addr_str: &addr_str,
        service_name: GIT_UPLOAD_PACK_SERVICE,
    };
    let recipient_channel = authenticate_and_open_exec_channel(
        &mut stream,
        &mut cipher_state,
        &target,
        &session_id,
        &pubkey,
        &key_pair,
    )?;

    let pack_acc =
        exchange_upload_pack_stream(&mut stream, &mut cipher_state, &addr_str, recipient_channel)?;

    unpack_git_packv2_to_files(&pack_acc)
}

/// Executes a 100% pure-Rust in-sandbox `SSHv2` `git-receive-pack` push over a TCP stream.
///
/// Authenticates in RAM with `ssh-ed25519`, negotiates `refs/heads/main` with `report-status`,
/// streams the `PACKv2` bundle in 16 KiB SSH channel frames, and verifies `unpack ok`.
///
/// # Errors
///
/// Returns [`VcsError`] if TCP connection, `known_hosts` verification, SSH authentication, pack
/// transmission, or remote ref update verification fails.
pub fn push_via_in_process_pure_rust_ssh(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<String, VcsError> {
    push_via_in_process_pure_rust_ssh_verified(remote, private_key_pem, None, files, commit_message)
}

/// Executes a pure-Rust `SSHv2` `git-receive-pack` push verifying against an optional vault-pinned
/// 32-byte Ed25519 host public key (or system `known_hosts` when `None`).
///
/// # Errors
///
/// Returns [`VcsError`] if host-key verification, authentication, or remote ref update fails.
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

/// Executes a pure-Rust `SSHv2` `git-receive-pack` push verifying against an optional primary
/// host pin and optional `[ssh.github.com]:443` fallback host pin.
///
/// # Errors
///
/// Returns [`VcsError`] if host-key verification, authentication, or remote ref update fails.
pub fn push_via_in_process_pure_rust_ssh_verified_with_alt_pin(
    remote: &SshGitRemoteUrl,
    private_key_pem: &str,
    expected_host_pubkey: Option<[u8; 32]>,
    alt_pin: Option<[u8; 32]>,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<String, VcsError> {
    let (mut seed, pubkey) = extract_ed25519_seed_and_pubkey_from_openssh_pem(
        private_key_pem.trim(),
    )
    .ok_or_else(|| VcsError::InvalidOperation {
        detail: "In-process pure-Rust SSHv2 push requires an OpenSSH ssh-ed25519 private key"
            .to_owned(),
    })?;
    let kp_res = Ed25519KeyPair::from_seed_and_public_key(&seed, &pubkey);
    seed.zeroize();
    let key_pair = kp_res.map_err(|err| VcsError::InvalidOperation {
        detail: format!("Invalid Ed25519 keypair for in-process SSHv2 push: {err}"),
    })?;

    let (new_sha, pack_bytes) = build_packv2_from_files(files, commit_message)?;
    let new_sha_hex = hex_sha1(&new_sha);

    let ConnectedSshEndpoint {
        mut stream,
        addr_str,
        host: connected_host,
        port: connected_port,
    } = connect_ssh_tcp_stream(remote)?;
    if let Err(err) = stream.set_read_timeout(Some(Duration::from_secs(SSH_SOCKET_IO_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "Failed setting SSHv2 read timeout");
    }
    if let Err(err) =
        stream.set_write_timeout(Some(Duration::from_secs(SSH_SOCKET_IO_TIMEOUT_SECS)))
    {
        tracing::debug!(error = %err, "Failed setting SSHv2 write timeout");
    }

    let effective_pin = select_effective_host_pin(
        remote,
        &connected_host,
        connected_port,
        expected_host_pubkey,
        alt_pin,
    );
    let (session_id, mut cipher_state) = perform_ssh_kex_handshake(
        &mut stream,
        &addr_str,
        &connected_host,
        connected_port,
        effective_pin,
    )?;
    let target = SshChannelExecTarget {
        remote,
        addr_str: &addr_str,
        service_name: GIT_RECEIVE_PACK_SERVICE,
    };
    let recipient_channel = authenticate_and_open_exec_channel(
        &mut stream,
        &mut cipher_state,
        &target,
        &session_id,
        &pubkey,
        &key_pair,
    )?;

    exchange_receive_pack_stream(
        &mut stream,
        &mut cipher_state,
        &addr_str,
        recipient_channel,
        &new_sha_hex,
        &pack_bytes,
    )?;
    Ok(new_sha_hex)
}

fn exchange_receive_pack_stream(
    stream: &mut TcpStream,
    cipher_state: &mut SshAes128GcmTransport,
    addr_str: &str,
    recipient_channel: u32,
    new_sha_hex: &str,
    pack_bytes: &[u8],
) -> Result<(), VcsError> {
    let mut adv_stream = Vec::new();
    let old_sha_hex = loop {
        let pkt = cipher_state
            .read_packet(stream)
            .map_err(|e| io_err(addr_str, &e))?;
        match pkt.first().copied() {
            Some(SSH_MSG_CHANNEL_DATA) if pkt.len() >= 9 => {
                let mut dcur = 5usize;
                if let Some(chunk) = read_wire_bytes(&pkt, &mut dcur) {
                    append_bounded_ssh_channel_chunk(
                        &mut adv_stream,
                        chunk,
                        MAX_SSH_ADV_STREAM_BYTES,
                        "git-receive-pack ref advertisement",
                    )?;
                    if find_subslice(&adv_stream, b"0000").is_some() {
                        let parsed = parse_first_pkt_line_sha1(&adv_stream)
                            .unwrap_or_else(|| ZERO_GIT_SHA1_HEX.to_owned());
                        break parsed;
                    }
                }
            }
            Some(
                SSH_MSG_CHANNEL_EOF
                | SSH_MSG_CHANNEL_CLOSE
                | SSH_MSG_CHANNEL_FAILURE
                | SSH_MSG_DISCONNECT,
            ) => {
                return Err(SshTransportError::ProtocolError {
                    detail: "SSH git-receive-pack closed before ref advertisement".to_owned(),
                }
                .into());
            }
            _ => {}
        }
    };

    let cmd_line = format!(
        "{old_sha_hex} {new_sha_hex} refs/heads/main\0report-status {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    let mut full_payload = format!("{:04x}{cmd_line}0000", cmd_line.len() + 4).into_bytes();
    full_payload.extend_from_slice(pack_bytes);

    for chunk in full_payload.chunks(SSH_CHANNEL_DATA_CHUNK_BYTES) {
        let mut data_msg = vec![SSH_MSG_CHANNEL_DATA];
        data_msg.extend_from_slice(&recipient_channel.to_be_bytes());
        write_wire_bytes(&mut data_msg, chunk);
        cipher_state
            .write_packet(stream, &data_msg)
            .map_err(|e| io_err(addr_str, &e))?;
    }

    let mut eof_msg = vec![SSH_MSG_CHANNEL_EOF];
    eof_msg.extend_from_slice(&recipient_channel.to_be_bytes());
    cipher_state
        .write_packet(stream, &eof_msg)
        .map_err(|e| io_err(addr_str, &e))?;

    let mut status_reply = Vec::new();
    loop {
        let pkt = cipher_state
            .read_packet(stream)
            .map_err(|e| io_err(addr_str, &e))?;
        match pkt.first().copied() {
            Some(SSH_MSG_CHANNEL_DATA) if pkt.len() >= 9 => {
                let mut dcur = 5usize;
                if let Some(chunk) = read_wire_bytes(&pkt, &mut dcur) {
                    append_bounded_ssh_channel_chunk(
                        &mut status_reply,
                        chunk,
                        MAX_SSH_STATUS_REPLY_BYTES,
                        "git-receive-pack status",
                    )?;
                }
            }
            Some(SSH_MSG_CHANNEL_EOF | SSH_MSG_CHANNEL_CLOSE) => break,
            Some(SSH_MSG_DISCONNECT | SSH_MSG_CHANNEL_FAILURE) => {
                return Err(SshTransportError::ProtocolError {
                    detail: "SSH server aborted git-receive-pack status stream".to_owned(),
                }
                .into());
            }
            _ => {}
        }
    }

    let status_text = String::from_utf8_lossy(&status_reply);
    if status_text.contains("ng refs/") || status_text.contains("unpack error") {
        return Err(VcsError::InvalidOperation {
            detail: format!("SSH git-receive-pack rejected push: {}", status_text.trim()),
        });
    }
    if !status_text.contains("unpack ok") {
        return Err(VcsError::InvalidOperation {
            detail: format!(
                "SSH git-receive-pack did not acknowledge unpack ok: {}",
                status_text.trim()
            ),
        });
    }
    Ok(())
}

fn authenticate_and_open_exec_channel(
    stream: &mut TcpStream,
    cipher_state: &mut SshAes128GcmTransport,
    target: &SshChannelExecTarget<'_>,
    session_id: &[u8; 32],
    pubkey: &[u8; 32],
    key_pair: &Ed25519KeyPair,
) -> Result<u32, VcsError> {
    let remote = target.remote;
    let addr_str = target.addr_str;
    let mut svc_req = vec![SSH_MSG_SERVICE_REQUEST];
    write_wire_bytes(&mut svc_req, b"ssh-userauth");
    cipher_state
        .write_packet(stream, &svc_req)
        .map_err(|e| io_err(addr_str, &e))?;
    let svc_acc = cipher_state
        .read_packet(stream)
        .map_err(|e| io_err(addr_str, &e))?;
    if svc_acc.first().copied() != Some(SSH_MSG_SERVICE_ACCEPT) {
        return Err(VcsError::InvalidOperation {
            detail: "SSH server rejected ssh-userauth service".to_owned(),
        });
    }

    let pub_wire = build_ed25519_pub_wire(pubkey);
    let mut sign_data = Vec::with_capacity(256);
    write_wire_bytes(&mut sign_data, session_id);
    sign_data.push(SSH_MSG_USERAUTH_REQUEST);
    write_wire_bytes(&mut sign_data, remote.user.as_bytes());
    write_wire_bytes(&mut sign_data, b"ssh-connection");
    write_wire_bytes(&mut sign_data, b"publickey");
    sign_data.push(1);
    write_wire_bytes(&mut sign_data, b"ssh-ed25519");
    write_wire_bytes(&mut sign_data, &pub_wire);

    let sig = key_pair.sign(&sign_data);
    let mut sig_wire = Vec::with_capacity(80);
    write_wire_bytes(&mut sig_wire, b"ssh-ed25519");
    write_wire_bytes(&mut sig_wire, sig.as_ref());

    let mut auth_req = Vec::with_capacity(256);
    auth_req.push(SSH_MSG_USERAUTH_REQUEST);
    write_wire_bytes(&mut auth_req, remote.user.as_bytes());
    write_wire_bytes(&mut auth_req, b"ssh-connection");
    write_wire_bytes(&mut auth_req, b"publickey");
    auth_req.push(1);
    write_wire_bytes(&mut auth_req, b"ssh-ed25519");
    write_wire_bytes(&mut auth_req, &pub_wire);
    write_wire_bytes(&mut auth_req, &sig_wire);

    cipher_state
        .write_packet(stream, &auth_req)
        .map_err(|e| io_err(addr_str, &e))?;
    let auth_resp = cipher_state
        .read_packet(stream)
        .map_err(|e| io_err(addr_str, &e))?;
    if auth_resp.first().copied() != Some(SSH_MSG_USERAUTH_SUCCESS) {
        return Err(VcsError::SandboxAccessDenied {
            path: remote.to_scp_string(),
            errno_code: crate::sandbox::SANDBOX_ERRNO_EACCES.to_owned(),
            reason: "SSHv2 server rejected Ed25519 publickey authentication".to_owned(),
        });
    }

    let mut chan_open = vec![SSH_MSG_CHANNEL_OPEN];
    write_wire_bytes(&mut chan_open, b"session");
    chan_open.extend_from_slice(&0u32.to_be_bytes());
    chan_open.extend_from_slice(&(2 * 1024 * 1024u32).to_be_bytes());
    chan_open.extend_from_slice(&32768u32.to_be_bytes());
    cipher_state
        .write_packet(stream, &chan_open)
        .map_err(|e| io_err(addr_str, &e))?;

    let chan_conf = cipher_state
        .read_packet(stream)
        .map_err(|e| io_err(addr_str, &e))?;
    let Some(&[b5, b6, b7, b8, ..]) = chan_conf.get(5..) else {
        return Err(VcsError::InvalidOperation {
            detail: "SSHv2 server did not confirm session channel open".to_owned(),
        });
    };
    if chan_conf.first().copied() != Some(SSH_MSG_CHANNEL_OPEN_CONFIRMATION) {
        return Err(VcsError::InvalidOperation {
            detail: "SSHv2 server did not confirm session channel open".to_owned(),
        });
    }
    let recipient_channel = u32::from_be_bytes([b5, b6, b7, b8]);

    let exec_cmd = format!("{} '/{}'", target.service_name, remote.repo_path);
    let mut chan_req = vec![SSH_MSG_CHANNEL_REQUEST];
    chan_req.extend_from_slice(&recipient_channel.to_be_bytes());
    write_wire_bytes(&mut chan_req, b"exec");
    chan_req.push(1);
    write_wire_bytes(&mut chan_req, exec_cmd.as_bytes());
    cipher_state
        .write_packet(stream, &chan_req)
        .map_err(|e| io_err(addr_str, &e))?;
    Ok(recipient_channel)
}

pub mod ssh_transport_loopback;
pub use ssh_transport_loopback::*;

pub(crate) struct SshAes128GcmTransport {
    pub(crate) tx_key: Aes128Gcm,
    pub(crate) rx_key: Aes128Gcm,
    pub(crate) tx_iv: [u8; 12],
    pub(crate) rx_iv: [u8; 12],
}

impl SshAes128GcmTransport {
    pub(crate) fn derive(k_mpint: &[u8], h: &[u8; 32], session_id: &[u8; 32]) -> Self {
        let iv_c2s = derive_ssh_key_bytes::<12>(k_mpint, h, b'A', session_id);
        let iv_s2c = derive_ssh_key_bytes::<12>(k_mpint, h, b'B', session_id);
        let mut key_c2s = derive_ssh_key_bytes::<16>(k_mpint, h, b'C', session_id);
        let mut key_s2c = derive_ssh_key_bytes::<16>(k_mpint, h, b'D', session_id);
        let tx_key = Aes128Gcm::new((&key_c2s).into());
        let rx_key = Aes128Gcm::new((&key_s2c).into());
        key_c2s.zeroize();
        key_s2c.zeroize();
        Self {
            tx_key,
            rx_key,
            tx_iv: iv_c2s,
            rx_iv: iv_s2c,
        }
    }

    pub(crate) fn derive_for_server(k_mpint: &[u8], h: &[u8; 32], session_id: &[u8; 32]) -> Self {
        let iv_c2s = derive_ssh_key_bytes::<12>(k_mpint, h, b'A', session_id);
        let iv_s2c = derive_ssh_key_bytes::<12>(k_mpint, h, b'B', session_id);
        let mut key_c2s = derive_ssh_key_bytes::<16>(k_mpint, h, b'C', session_id);
        let mut key_s2c = derive_ssh_key_bytes::<16>(k_mpint, h, b'D', session_id);
        let tx_key = Aes128Gcm::new((&key_s2c).into());
        let rx_key = Aes128Gcm::new((&key_c2s).into());
        key_c2s.zeroize();
        key_s2c.zeroize();
        Self {
            tx_key,
            rx_key,
            tx_iv: iv_s2c,
            rx_iv: iv_c2s,
        }
    }

    pub(crate) fn write_packet(
        &mut self,
        stream: &mut TcpStream,
        payload: &[u8],
    ) -> std::io::Result<()> {
        let block_size = 16usize;
        let unpadded = 1 + payload.len();
        let rem = unpadded % block_size;
        let mut pad_len = if rem == 0 { 0 } else { block_size - rem };
        if pad_len < 4 {
            pad_len += block_size;
        }
        let packet_len = u32::try_from(1 + payload.len() + pad_len)
            .map_err(|err| std::io::Error::other(format!("SSH packet length overflow: {err}")))?;
        let aad = packet_len.to_be_bytes();

        let mut plain = Vec::with_capacity(packet_len as usize);
        plain.push(u8::try_from(pad_len).unwrap_or(4));
        plain.extend_from_slice(payload);
        plain.resize(plain.len() + pad_len, 0u8);

        let nonce = Nonce::from(self.tx_iv);
        let tag = self
            .tx_key
            .encrypt_inout_detached(&nonce, &aad, plain.as_mut_slice().into())
            .map_err(|err| std::io::Error::other(format!("AES-128-GCM encrypt failed: {err}")))?;
        increment_gcm_iv(&mut self.tx_iv);

        stream.write_all(&aad)?;
        stream.write_all(&plain)?;
        stream.write_all(tag.as_slice())?;
        stream.flush()
    }

    pub(crate) fn read_packet(&mut self, stream: &mut TcpStream) -> std::io::Result<Vec<u8>> {
        let mut aad = [0u8; 4];
        stream.read_exact(&mut aad)?;
        let packet_len = u32::from_be_bytes(aad) as usize;
        if !(5..=4 * 1024 * 1024).contains(&packet_len) {
            return Err(std::io::Error::other("Invalid SSH AES-GCM packet length"));
        }
        let mut buf = vec![0u8; packet_len];
        stream.read_exact(&mut buf)?;
        let mut tag_bytes = [0u8; 16];
        stream.read_exact(&mut tag_bytes)?;

        let nonce = Nonce::from(self.rx_iv);
        let tag = Tag::from(tag_bytes);
        self.rx_key
            .decrypt_inout_detached(&nonce, &aad, buf.as_mut_slice().into(), &tag)
            .map_err(|err| {
                std::io::Error::other(format!("AES-128-GCM auth tag verification failed: {err}"))
            })?;
        increment_gcm_iv(&mut self.rx_iv);

        let pad_byte = buf
            .first()
            .copied()
            .ok_or_else(|| std::io::Error::other("Empty decrypted SSH packet"))?;
        let pad_len = usize::from(pad_byte);
        let end = buf
            .len()
            .checked_sub(pad_len)
            .ok_or_else(|| std::io::Error::other("Invalid SSH padding length"))?;
        let payload = buf
            .get(1..end)
            .ok_or_else(|| std::io::Error::other("Invalid SSH padding length"))?;
        Ok(payload.to_vec())
    }
}

const fn increment_gcm_iv(iv: &mut [u8; 12]) {
    let [_, _, _, _, b4, b5, b6, b7, b8, b9, b10, b11] = *iv;
    let ctr = u64::from_be_bytes([b4, b5, b6, b7, b8, b9, b10, b11]);
    let [n0, n1, n2, n3, n4, n5, n6, n7] = ctr.wrapping_add(1).to_be_bytes();
    let [i0, i1, i2, i3, ..] = *iv;
    *iv = [i0, i1, i2, i3, n0, n1, n2, n3, n4, n5, n6, n7];
}

mod kex_wire;
pub(crate) use kex_wire::*;
