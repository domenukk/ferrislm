//! In-process loopback Git Smart-HTTP and Smart-HTTPS (`rustls` TLS 1.3) servers
//! for integration testing of `git-upload-pack` and `git-receive-pack` flows.

#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;
use std::{collections::BTreeMap, net::SocketAddr};

use super::SharedRemoteFileMap;
#[cfg(any(target_arch = "wasm32", test, debug_assertions))]
use super::invalid_op;
#[cfg(not(target_arch = "wasm32"))]
use super::{
    CONTENT_TYPE_UPLOAD_PACK_ADV, HEADER_END_BYTES, HTTP_METHOD_GET, HTTP_METHOD_POST,
    MAX_GIT_HTTP_BODY_BYTES, MAX_GIT_HTTP_HEADER_BYTES, build_smart_http_info_refs_advertisement,
};
use crate::engine::VcsError;
#[cfg(not(target_arch = "wasm32"))]
use crate::{
    ssh_transport_pack::{build_packv2_from_files, unpack_git_packv2_to_files},
    ssh_wire_keys::{find_subslice, io_err},
};

#[cfg(not(target_arch = "wasm32"))]
const INITIAL_REQ_BUF_BYTES: usize = 4096;
#[cfg(not(target_arch = "wasm32"))]
const READ_CHUNK_BYTES: usize = 8192;
#[cfg(not(target_arch = "wasm32"))]
const MAX_LOOPBACK_CONNECTIONS: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const LOOPBACK_READ_TIMEOUT_SECS: u64 = 5;
#[cfg(not(target_arch = "wasm32"))]
const LOOPBACK_BIND_ADDR: &str = "127.0.0.1:0";
#[cfg(not(target_arch = "wasm32"))]
const STATUS_200_OK: &str = "200 OK";
#[cfg(not(target_arch = "wasm32"))]
const STATUS_400_BAD_REQUEST: &str = "400 Bad Request";
#[cfg(not(target_arch = "wasm32"))]
const STATUS_404_NOT_FOUND: &str = "404 Not Found";
#[cfg(not(target_arch = "wasm32"))]
const CONTENT_TYPE_UPLOAD_PACK_RESULT: &str = "application/x-git-upload-pack-result";
#[cfg(not(target_arch = "wasm32"))]
const CONTENT_TYPE_RECEIVE_PACK_RESULT: &str = "application/x-git-receive-pack-result";

#[cfg(not(target_arch = "wasm32"))]
fn read_smart_http_request<R: std::io::Read>(stream: &mut R) -> Option<(String, String, Vec<u8>)> {
    let mut req_bytes = Vec::with_capacity(INITIAL_REQ_BUF_BYTES);
    let mut chunk = [0u8; READ_CHUNK_BYTES];
    let hdr_end = loop {
        if let Some(pos) = find_subslice(&req_bytes, HEADER_END_BYTES) {
            break Some(pos);
        }
        if req_bytes.len() > MAX_GIT_HTTP_HEADER_BYTES {
            return None;
        }
        match stream.read(&mut chunk) {
            Ok(0) => break None,
            Err(err) => {
                tracing::trace!(error = %err, "Smart-HTTP request header read failed");
                break None;
            }
            Ok(n) => req_bytes.extend_from_slice(chunk.get(..n).unwrap_or(&[])),
        }
    }?;
    let hdr_str = String::from_utf8_lossy(req_bytes.get(..hdr_end).unwrap_or(&[])).into_owned();
    let content_len: usize = match hdr_str
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim().eq_ignore_ascii_case("content-length").then(|| {
                match v.trim().parse::<usize>().as_ref() {
                    Ok(&n) => n,
                    Err(_parse_err) => 0,
                }
            })
        })
        .as_ref()
    {
        Some(&len) => len,
        None => 0,
    };
    if content_len > MAX_GIT_HTTP_BODY_BYTES {
        return None;
    }
    let body_start = hdr_end.checked_add(HEADER_END_BYTES.len())?;
    let target_total = body_start.checked_add(content_len)?;
    while req_bytes.len() < target_total {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Err(err) => {
                tracing::trace!(error = %err, "Smart-HTTP request body read failed");
                break;
            }
            Ok(n) => {
                let rem = target_total.saturating_sub(req_bytes.len());
                req_bytes.extend_from_slice(chunk.get(..n.min(rem)).unwrap_or(&[]));
            }
        }
    }
    let mut parts = hdr_str.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("").to_owned();
    Some((
        method,
        path,
        req_bytes.get(body_start..).unwrap_or(&[]).to_vec(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn write_http_response<W: std::io::Write>(
    stream: &mut W,
    status_line: &str,
    content_type: Option<&str>,
    body: &[u8],
) {
    let ct = content_type.map_or_else(String::new, |c| format!("Content-Type: {c}\r\n"));
    let hdr = format!(
        "HTTP/1.1 {status_line}\r\n{ct}Content-Length: {}\r\n\r\n",
        body.len()
    );
    let res = stream
        .write_all(hdr.as_bytes())
        .and_then(|()| {
            if body.is_empty() {
                Ok(())
            } else {
                stream.write_all(body)
            }
        })
        .and_then(|()| stream.flush());
    if let Err(err) = res {
        tracing::trace!(error = %err, status_line, "Smart-HTTP server write failed");
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_smart_http_request<W: std::io::Write>(
    stream: &mut W,
    method: &str,
    path: &str,
    body: &[u8],
    clean_repo: &str,
    state_bg: &SharedRemoteFileMap,
) {
    let lock_clone = || {
        state_bg
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    };
    if method == HTTP_METHOD_GET
        && path == format!("{clean_repo}/info/refs?service=git-upload-pack")
    {
        match build_packv2_from_files(&lock_clone(), "Smart-HTTP HEAD") {
            Ok((sha, _)) => write_http_response(
                stream,
                STATUS_200_OK,
                Some(CONTENT_TYPE_UPLOAD_PACK_ADV),
                &build_smart_http_info_refs_advertisement(&sha),
            ),
            Err(err) => tracing::debug!(error = %err, "Failed building PACKv2 for info/refs"),
        }
    } else if method == HTTP_METHOD_POST && path == format!("{clean_repo}/git-upload-pack") {
        let pack_opt = if find_subslice(body, b"want ").is_some() {
            match build_packv2_from_files(&lock_clone(), "Smart-HTTP HEAD") {
                Ok((_, pack)) => Some(pack),
                Err(err) => {
                    tracing::debug!(error = %err, "Failed building PACKv2 for upload-pack");
                    None
                }
            }
        } else {
            None
        };
        if let Some(pack) = pack_opt {
            let mut payload = b"0008NAK\n".to_vec();
            payload.extend_from_slice(&pack);
            write_http_response(
                stream,
                STATUS_200_OK,
                Some(CONTENT_TYPE_UPLOAD_PACK_RESULT),
                &payload,
            );
        } else {
            write_http_response(stream, STATUS_400_BAD_REQUEST, None, &[]);
        }
    } else if method == HTTP_METHOD_POST && path == format!("{clean_repo}/git-receive-pack") {
        match unpack_git_packv2_to_files(body) {
            Ok(unpacked) => {
                state_bg
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .extend(unpacked);
                write_http_response(
                    stream,
                    STATUS_200_OK,
                    Some(CONTENT_TYPE_RECEIVE_PACK_RESULT),
                    b"000eunpack ok\n0000",
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "Smart-HTTP receive-pack unpack failed");
                write_http_response(stream, STATUS_400_BAD_REQUEST, None, &[]);
            }
        }
    } else {
        write_http_response(stream, STATUS_404_NOT_FOUND, None, &[]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_loopback_server_loop<F>(
    repo_path: &str,
    initial_files: BTreeMap<String, Vec<u8>>,
    mut handle_tcp: F,
) -> Result<(SocketAddr, SharedRemoteFileMap), VcsError>
where
    F: FnMut(std::net::TcpStream, &str, &SharedRemoteFileMap) + Send + 'static,
{
    let listener = std::net::TcpListener::bind(LOOPBACK_BIND_ADDR)
        .map_err(|e| io_err(LOOPBACK_BIND_ADDR, &e))?;
    let addr = listener
        .local_addr()
        .map_err(|e| io_err(LOOPBACK_BIND_ADDR, &e))?;
    let state = std::sync::Arc::new(std::sync::Mutex::new(initial_files));
    let state_bg = std::sync::Arc::clone(&state);
    let clean_repo = format!("/{}", repo_path.trim_matches('/'));
    std::thread::spawn(move || {
        for incoming_res in listener.incoming().take(MAX_LOOPBACK_CONNECTIONS) {
            let tcp = match incoming_res {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!(error = %err, "Smart-HTTP loopback listener accept failed");
                    continue;
                }
            };
            if let Err(err) =
                tcp.set_read_timeout(Some(Duration::from_secs(LOOPBACK_READ_TIMEOUT_SECS)))
            {
                tracing::trace!(error = %err, "Smart-HTTP server read timeout setup failed");
            }
            handle_tcp(tcp, &clean_repo, &state_bg);
        }
    });
    Ok((addr, state))
}

/// Spawns a loopback Git Smart-HTTP server on `127.0.0.1:0` for `repo_path`.
///
/// Supports `info/refs?service=git-upload-pack`, `git-upload-pack` (`PACKv2`), and `git-receive-pack`.
///
/// # Errors
///
/// Returns [`VcsError`] if binding the loopback listener fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_loopback_smart_http_git_server(
    repo_path: &str,
    initial_files: BTreeMap<String, Vec<u8>>,
) -> Result<(SocketAddr, SharedRemoteFileMap), VcsError> {
    spawn_loopback_server_loop(
        repo_path,
        initial_files,
        |mut stream, clean_repo, state_bg| {
            if let Some((method, path, body)) = read_smart_http_request(&mut stream) {
                dispatch_smart_http_request(
                    &mut stream,
                    &method,
                    &path,
                    &body,
                    clean_repo,
                    state_bg,
                );
            }
        },
    )
}

/// Spawns a loopback Git Smart-HTTP server on wasm32 targets (unsupported).
///
/// # Errors
///
/// Always returns [`VcsError::InvalidOperation`] on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn spawn_loopback_smart_http_git_server(
    _repo_path: &str,
    _initial_files: BTreeMap<String, Vec<u8>>,
) -> Result<(SocketAddr, SharedRemoteFileMap), VcsError> {
    Err(invalid_op(
        "Smart-HTTP loopback server is not supported on wasm32",
    ))
}

/// Spawns a loopback `rustls` TLS 1.3 Git Smart-HTTPS server on `127.0.0.1:0` for `repo_path` (`L166.B.4`, `L168.A.9`).
///
/// # Errors
///
/// Returns [`VcsError`] if TLS certificate/key setup or listener binding fails.
#[cfg(all(not(target_arch = "wasm32"), any(test, debug_assertions)))]
pub fn spawn_loopback_tls_smart_http_git_server(
    repo_path: &str,
    initial_files: BTreeMap<String, Vec<u8>>,
    cert_der: Vec<u8>,
    key_pkcs8_der: Vec<u8>,
) -> Result<(SocketAddr, SharedRemoteFileMap), VcsError> {
    let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let cert = rustls_pki_types::CertificateDer::from(cert_der);
    let key = rustls_pki_types::PrivateKeyDer::Pkcs8(rustls_pki_types::PrivatePkcs8KeyDer::from(
        key_pkcs8_der,
    ));
    let server_cfg = std::sync::Arc::new(
        rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| invalid_op(format!("rustls ServerConfig protocol error: {e}")))?
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .map_err(|e| invalid_op(format!("rustls ServerConfig cert error: {e}")))?,
    );
    spawn_loopback_server_loop(
        repo_path,
        initial_files,
        move |tcp, clean_repo, state_bg| {
            let Ok(conn) = rustls::ServerConnection::new(std::sync::Arc::clone(&server_cfg)) else {
                return;
            };
            let mut tls_stream = rustls::StreamOwned::new(conn, tcp);
            if let Some((method, path, body)) = read_smart_http_request(&mut tls_stream) {
                dispatch_smart_http_request(
                    &mut tls_stream,
                    &method,
                    &path,
                    &body,
                    clean_repo,
                    state_bg,
                );
            }
            tls_stream.conn.send_close_notify();
            if let Err(err) = std::io::Write::flush(&mut tls_stream) {
                tracing::trace!(error = %err, "Smart-HTTPS flush on close failed");
            }
        },
    )
}
