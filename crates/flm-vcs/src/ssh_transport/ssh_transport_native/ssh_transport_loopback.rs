//! In-process loopback `SSHv2` and `git-upload-pack` test server.
//!
//! Provides loopback SSH server capabilities for integration testing of the
//! pure-Rust `SSHv2` client and `PACKv2` negotiation without external `sshd` binaries.

use std::{
    collections::BTreeMap,
    io::Write,
    net::{SocketAddr, TcpListener},
    sync::{Arc, Mutex},
    time::Duration,
};

use ring::{
    agreement::{EphemeralPrivateKey, UnparsedPublicKey, X25519},
    rand::SystemRandom,
    signature::{ED25519, Ed25519KeyPair, KeyPair},
};

use super::{
    ExchangeHashInputs, SSH_MSG_CHANNEL_CLOSE, SSH_MSG_CHANNEL_DATA, SSH_MSG_CHANNEL_EOF,
    SSH_MSG_CHANNEL_OPEN_CONFIRMATION, SSH_MSG_CHANNEL_SUCCESS, SSH_MSG_KEX_ECDH_REPLY,
    SSH_MSG_NEWKEYS, SSH_MSG_SERVICE_ACCEPT, SSH_MSG_USERAUTH_FAILURE, SSH_MSG_USERAUTH_REQUEST,
    SSH_MSG_USERAUTH_SUCCESS, SshAes128GcmTransport, build_kexinit_payload, compute_exchange_hash,
    encode_ssh_mpint, read_ssh_banner_line, read_unencrypted_ssh_packet,
    write_unencrypted_ssh_packet,
};
use crate::{
    engine::VcsError,
    ssh_transport_pack::{
        build_ed25519_pub_wire, build_packv2_from_files, hex_sha1, io_err, read_wire_bytes,
        write_wire_bytes,
    },
};

/// Spawns a real loopback `SSHv2` + `git-upload-pack` (`PACKv2`) server on `127.0.0.1:0`.
///
/// Uses `curve25519-sha256` + `aes128-gcm@openssh.com` + `ssh-ed25519` signature verification
/// for one test connection and returns its listening [`SocketAddr`].
///
/// # Errors
///
/// Returns [`VcsError`] if binding the loopback listener fails.
pub fn spawn_loopback_ssh_git_upload_pack_server(
    authorized_client_pubkey: [u8; 32],
    repo_files: &BTreeMap<String, Vec<u8>>,
) -> Result<SocketAddr, VcsError> {
    spawn_loopback_ssh_server_internal(authorized_client_pubkey, repo_files, false)
}

/// Spawns a loopback `SSHv2` server that intentionally corrupts its `_host_sig` Ed25519 signature
/// over the exchange hash `H`, allowing tests to verify that the client rejects forged host keys.
///
/// # Errors
///
/// Returns [`VcsError`] if binding the loopback listener fails.
pub fn spawn_loopback_ssh_git_upload_pack_server_with_tampered_host_sig(
    authorized_client_pubkey: [u8; 32],
    repo_files: &BTreeMap<String, Vec<u8>>,
) -> Result<SocketAddr, VcsError> {
    spawn_loopback_ssh_server_internal(authorized_client_pubkey, repo_files, true)
}

/// Spawns a real loopback `SSHv2` + `git-receive-pack` (`PACKv2`) push server on `127.0.0.1:0`.
///
/// Verifies the client's `ssh-ed25519` userauth signature, receives the pushed `PACKv2` stream,
/// unpacks the pushed working tree into the returned shared state map, and replies with
/// `unpack ok` + `ok refs/heads/main`.
///
/// # Errors
///
/// Returns [`VcsError`] if binding the loopback listener fails.
pub fn spawn_loopback_ssh_git_receive_pack_server(
    authorized_client_pubkey: [u8; 32],
    initial_files: BTreeMap<String, Vec<u8>>,
) -> Result<(SocketAddr, crate::ssh_transport::SharedRemoteFileState), VcsError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: "127.0.0.1:0".to_owned(),
            detail: format!("Failed binding loopback SSHv2 receive-pack listener: {err}"),
        })
    })?;
    let local_addr = listener.local_addr().map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: "127.0.0.1:0".to_owned(),
            detail: err.to_string(),
        })
    })?;
    let (initial_sha, _initial_pack) =
        build_packv2_from_files(&initial_files, "Initial SSHv2 receive-pack state")?;
    let shared_state = Arc::new(Mutex::new(initial_files));
    let thread_state = Arc::clone(&shared_state);

    std::thread::spawn(move || {
        if let Err(err) = run_loopback_receive_pack_connection(
            &listener,
            &authorized_client_pubkey,
            &initial_sha,
            &thread_state,
        ) {
            tracing::debug!("Loopback SSHv2 receive-pack connection ended: {err}");
        }
    });

    Ok((local_addr, shared_state))
}

fn run_loopback_receive_pack_connection(
    listener: &TcpListener,
    authorized_client_pubkey: &[u8; 32],
    initial_sha: &[u8; 20],
    shared_state: &Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
) -> Result<(), VcsError> {
    let (mut stream, _peer) = listener.accept().map_err(|e| io_err("127.0.0.1:0", &e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let (exchange_hash, mut server_cipher) = perform_loopback_sshd_kex(&mut stream, false)?;
    if !authenticate_loopback_sshd_client(
        &mut stream,
        &mut server_cipher,
        &exchange_hash,
        authorized_client_pubkey,
    )? {
        return Ok(());
    }
    serve_loopback_receive_pack_channel(&mut stream, &mut server_cipher, initial_sha, shared_state)
}

fn serve_loopback_receive_pack_channel(
    stream: &mut std::net::TcpStream,
    server_cipher: &mut SshAes128GcmTransport,
    initial_sha: &[u8; 20],
    shared_state: &Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
) -> Result<(), VcsError> {
    let _chan_open = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut open_conf = vec![SSH_MSG_CHANNEL_OPEN_CONFIRMATION];
    open_conf.extend_from_slice(&0u32.to_be_bytes());
    open_conf.extend_from_slice(&0u32.to_be_bytes());
    open_conf.extend_from_slice(&(2 * 1024 * 1024u32).to_be_bytes());
    open_conf.extend_from_slice(&32768u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &open_conf)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let _chan_req = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut chan_succ = vec![SSH_MSG_CHANNEL_SUCCESS];
    chan_succ.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &chan_succ)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let head_hex = hex_sha1(initial_sha);
    let adv_line = format!(
        "{head_hex} refs/heads/main\0report-status {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    let adv_pkt = format!("{:04x}{adv_line}0000", adv_line.len() + 4);
    let mut adv_msg = vec![SSH_MSG_CHANNEL_DATA];
    adv_msg.extend_from_slice(&0u32.to_be_bytes());
    write_wire_bytes(&mut adv_msg, adv_pkt.as_bytes());
    server_cipher
        .write_packet(stream, &adv_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut received = Vec::new();
    loop {
        let pkt = server_cipher
            .read_packet(stream)
            .map_err(|e| io_err("127.0.0.1:0", &e))?;
        match pkt.first().copied() {
            Some(SSH_MSG_CHANNEL_DATA) if pkt.len() >= 9 => {
                let mut dcur = 5usize;
                if let Some(chunk) = read_wire_bytes(&pkt, &mut dcur) {
                    received.extend_from_slice(chunk);
                }
            }
            Some(SSH_MSG_CHANNEL_EOF | SSH_MSG_CHANNEL_CLOSE) => break,
            _ => {}
        }
    }

    let unpacked = crate::ssh_transport_pack::unpack_git_packv2_to_files(&received)?;
    {
        let mut guard = match shared_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = unpacked;
    }

    let report_payload = b"000eunpack ok\n0019ok refs/heads/main\n0000";
    let mut status_msg = vec![SSH_MSG_CHANNEL_DATA];
    status_msg.extend_from_slice(&0u32.to_be_bytes());
    write_wire_bytes(&mut status_msg, report_payload);
    server_cipher
        .write_packet(stream, &status_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut eof_msg = vec![SSH_MSG_CHANNEL_EOF];
    eof_msg.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &eof_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut close_msg = vec![SSH_MSG_CHANNEL_CLOSE];
    close_msg.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &close_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    Ok(())
}

fn spawn_loopback_ssh_server_internal(
    authorized_client_pubkey: [u8; 32],
    repo_files: &BTreeMap<String, Vec<u8>>,
    tamper_host_sig: bool,
) -> Result<SocketAddr, VcsError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: "127.0.0.1:0".to_owned(),
            detail: format!("Failed binding loopback SSHv2 listener: {err}"),
        })
    })?;
    let local_addr = listener.local_addr().map_err(|err| {
        VcsError::BoxVfsError(flm_box::BoxError::IoError {
            path: "127.0.0.1:0".to_owned(),
            detail: err.to_string(),
        })
    })?;

    let (head_sha, pack_bytes) =
        build_packv2_from_files(repo_files, "Initial commit via pure-Rust SSHv2 PACKv2")?;

    std::thread::spawn(move || {
        if let Err(err) = run_loopback_sshd_connection(
            &listener,
            &authorized_client_pubkey,
            &head_sha,
            &pack_bytes,
            tamper_host_sig,
        ) {
            tracing::debug!("Loopback SSHv2 server connection ended: {err}");
        }
    });

    Ok(local_addr)
}

fn run_loopback_sshd_connection(
    listener: &TcpListener,
    authorized_client_pubkey: &[u8; 32],
    head_sha: &[u8; 20],
    pack_bytes: &[u8],
    tamper_host_sig: bool,
) -> Result<(), VcsError> {
    let (mut stream, _peer) = listener.accept().map_err(|e| io_err("127.0.0.1:0", &e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let (exchange_hash, mut server_cipher) =
        perform_loopback_sshd_kex(&mut stream, tamper_host_sig)?;
    if !authenticate_loopback_sshd_client(
        &mut stream,
        &mut server_cipher,
        &exchange_hash,
        authorized_client_pubkey,
    )? {
        return Ok(());
    }
    serve_loopback_upload_pack_channel(&mut stream, &mut server_cipher, head_sha, pack_bytes)
}

fn perform_loopback_sshd_kex(
    stream: &mut std::net::TcpStream,
    tamper_host_sig: bool,
) -> Result<([u8; 32], SshAes128GcmTransport), VcsError> {
    let server_banner = crate::SSH_CLIENT_BANNER_STR.as_bytes();
    stream
        .write_all(&[server_banner, b"\r\n"].concat())
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let client_banner = read_ssh_banner_line(stream).map_err(|e| io_err("127.0.0.1:0", &e))?;

    let rng = SystemRandom::new();
    let server_kexinit = build_kexinit_payload(&rng)?;
    write_unencrypted_ssh_packet(stream, &server_kexinit, 0)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let client_kexinit =
        read_unencrypted_ssh_packet(stream).map_err(|e| io_err("127.0.0.1:0", &e))?;
    let ecdh_init = read_unencrypted_ssh_packet(stream).map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut icur = 1usize;
    let client_eph_pub =
        read_wire_bytes(&ecdh_init, &mut icur).ok_or_else(|| VcsError::InvalidOperation {
            detail: "Missing client ECDH public key".to_owned(),
        })?;

    let server_eph_priv =
        EphemeralPrivateKey::generate(&X25519, &rng).map_err(|err| VcsError::InvalidOperation {
            detail: format!("Server X25519 generation failed: {err}"),
        })?;
    let server_eph_pub =
        server_eph_priv
            .compute_public_key()
            .map_err(|err| VcsError::InvalidOperation {
                detail: format!("Server X25519 public key failed: {err}"),
            })?;
    let shared_secret_mpint = ring::agreement::agree_ephemeral(
        server_eph_priv,
        &UnparsedPublicKey::new(&X25519, client_eph_pub),
        encode_ssh_mpint,
    )
    .map_err(|err| VcsError::InvalidOperation {
        detail: format!("Server X25519 agreement failed: {err}"),
    })?;

    let host_seed = [0x42u8; 32];
    let host_kp = Ed25519KeyPair::from_seed_unchecked(&host_seed).map_err(|err| {
        VcsError::InvalidOperation {
            detail: format!("Host Ed25519 seed failed: {err}"),
        }
    })?;
    let mut host_pub = [0u8; 32];
    host_pub.copy_from_slice(host_kp.public_key().as_ref());
    let host_key_blob = build_ed25519_pub_wire(&host_pub);

    let exchange_hash = compute_exchange_hash(&ExchangeHashInputs {
        v_c: client_banner.as_bytes(),
        v_s: server_banner,
        i_c: &client_kexinit,
        i_s: &server_kexinit,
        k_s: &host_key_blob,
        q_c: client_eph_pub,
        q_s: server_eph_pub.as_ref(),
        k_mpint: &shared_secret_mpint,
    });
    let host_sig = host_kp.sign(&exchange_hash);
    let mut sig_bytes = host_sig.as_ref().to_vec();
    if tamper_host_sig && let Some(first) = sig_bytes.first_mut() {
        *first ^= 0xFF;
    }
    let mut host_sig_blob = Vec::new();
    write_wire_bytes(&mut host_sig_blob, b"ssh-ed25519");
    write_wire_bytes(&mut host_sig_blob, &sig_bytes);

    let mut ecdh_reply = vec![SSH_MSG_KEX_ECDH_REPLY];
    write_wire_bytes(&mut ecdh_reply, &host_key_blob);
    write_wire_bytes(&mut ecdh_reply, server_eph_pub.as_ref());
    write_wire_bytes(&mut ecdh_reply, &host_sig_blob);
    write_unencrypted_ssh_packet(stream, &ecdh_reply, 1).map_err(|e| io_err("127.0.0.1:0", &e))?;

    write_unencrypted_ssh_packet(stream, &[SSH_MSG_NEWKEYS], 2)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let _newkeys = read_unencrypted_ssh_packet(stream).map_err(|e| io_err("127.0.0.1:0", &e))?;

    let server_cipher = SshAes128GcmTransport::derive_for_server(
        &shared_secret_mpint,
        &exchange_hash,
        &exchange_hash,
    );
    Ok((exchange_hash, server_cipher))
}

fn authenticate_loopback_sshd_client(
    stream: &mut std::net::TcpStream,
    server_cipher: &mut SshAes128GcmTransport,
    exchange_hash: &[u8; 32],
    authorized_client_pubkey: &[u8; 32],
) -> Result<bool, VcsError> {
    let _svc_req = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut svc_acc = vec![SSH_MSG_SERVICE_ACCEPT];
    write_wire_bytes(&mut svc_acc, b"ssh-userauth");
    server_cipher
        .write_packet(stream, &svc_acc)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let auth_pkt = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    if !verify_client_userauth_ed25519(&auth_pkt, exchange_hash, authorized_client_pubkey) {
        let mut fail = vec![SSH_MSG_USERAUTH_FAILURE];
        write_wire_bytes(&mut fail, b"publickey");
        fail.push(0);
        server_cipher
            .write_packet(stream, &fail)
            .map_err(|e| io_err("127.0.0.1:0", &e))?;
        return Ok(false);
    }
    server_cipher
        .write_packet(stream, &[SSH_MSG_USERAUTH_SUCCESS])
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    Ok(true)
}

fn serve_loopback_upload_pack_channel(
    stream: &mut std::net::TcpStream,
    server_cipher: &mut SshAes128GcmTransport,
    head_sha: &[u8; 20],
    pack_bytes: &[u8],
) -> Result<(), VcsError> {
    let _chan_open = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut open_conf = vec![SSH_MSG_CHANNEL_OPEN_CONFIRMATION];
    open_conf.extend_from_slice(&0u32.to_be_bytes());
    open_conf.extend_from_slice(&0u32.to_be_bytes());
    open_conf.extend_from_slice(&(2 * 1024 * 1024u32).to_be_bytes());
    open_conf.extend_from_slice(&32768u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &open_conf)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let _chan_req = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    let mut chan_succ = vec![SSH_MSG_CHANNEL_SUCCESS];
    chan_succ.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &chan_succ)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let head_hex = hex_sha1(head_sha);
    let adv_line = format!(
        "{head_hex} HEAD\0ofs-delta {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    let adv_pkt = format!("{:04x}{adv_line}0000", adv_line.len() + 4);
    let mut adv_msg = vec![SSH_MSG_CHANNEL_DATA];
    adv_msg.extend_from_slice(&0u32.to_be_bytes());
    write_wire_bytes(&mut adv_msg, adv_pkt.as_bytes());
    server_cipher
        .write_packet(stream, &adv_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let _client_want = server_cipher
        .read_packet(stream)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut pack_payload = b"0008NAK\n".to_vec();
    pack_payload.extend_from_slice(pack_bytes);
    let mut data_msg = vec![SSH_MSG_CHANNEL_DATA];
    data_msg.extend_from_slice(&0u32.to_be_bytes());
    write_wire_bytes(&mut data_msg, &pack_payload);
    server_cipher
        .write_packet(stream, &data_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut eof_msg = vec![SSH_MSG_CHANNEL_EOF];
    eof_msg.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &eof_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;

    let mut close_msg = vec![SSH_MSG_CHANNEL_CLOSE];
    close_msg.extend_from_slice(&0u32.to_be_bytes());
    server_cipher
        .write_packet(stream, &close_msg)
        .map_err(|e| io_err("127.0.0.1:0", &e))?;
    Ok(())
}

fn verify_client_userauth_ed25519(
    auth_pkt: &[u8],
    session_id: &[u8; 32],
    expected_pubkey: &[u8; 32],
) -> bool {
    if auth_pkt.first().copied() != Some(SSH_MSG_USERAUTH_REQUEST) {
        return false;
    }
    let mut cur = 1usize;
    let Some(user) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    let Some(service) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    let Some(method) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    if auth_pkt.get(cur).copied() != Some(1) {
        return false;
    }
    cur += 1;
    let Some(algo) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    let Some(pub_wire) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    let Some(sig_wire) = read_wire_bytes(auth_pkt, &mut cur) else {
        return false;
    };
    let expected_pub_wire = build_ed25519_pub_wire(expected_pubkey);
    if pub_wire != expected_pub_wire {
        return false;
    }
    let mut scur = 0usize;
    let Some(_sig_algo) = read_wire_bytes(sig_wire, &mut scur) else {
        return false;
    };
    let Some(sig_bytes) = read_wire_bytes(sig_wire, &mut scur) else {
        return false;
    };

    let mut signed_data = Vec::with_capacity(256);
    write_wire_bytes(&mut signed_data, session_id);
    signed_data.push(SSH_MSG_USERAUTH_REQUEST);
    write_wire_bytes(&mut signed_data, user);
    write_wire_bytes(&mut signed_data, service);
    write_wire_bytes(&mut signed_data, method);
    signed_data.push(1);
    write_wire_bytes(&mut signed_data, algo);
    write_wire_bytes(&mut signed_data, pub_wire);

    match ring::signature::UnparsedPublicKey::new(&ED25519, expected_pubkey)
        .verify(&signed_data, sig_bytes)
    {
        Ok(()) => true,
        Err(err) => {
            tracing::debug!(error = %err, "Client SSH userauth Ed25519 signature verification failed");
            false
        }
    }
}
