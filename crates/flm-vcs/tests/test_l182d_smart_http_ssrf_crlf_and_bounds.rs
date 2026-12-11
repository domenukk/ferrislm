// verification-level: V5
#![cfg(test)]
#![forbid(unsafe_code)]
//! V5 integration tests for `L182.D` `P0-1`:
//! 1. `flm-vcs` Smart-HTTP SSRF rejection on loopback, RFC1918, metadata, CGNAT, ULA, link-local,
//!    IPv4-mapped/transition IPv6, unspecified, and decimal-dword IPv4 targets (zero socket connect).
//! 2. CR/LF, NUL, control-character, userinfo (`@`), and backslash rejection prior to request formatting.
//! 3. Bounded response reading enforcing [`MAX_SMART_HTTP_RESPONSE_BYTES`] loudly without OOM or silent truncation.

use std::{
    collections::BTreeMap,
    io::{Read as _, Write as _},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_box::{BoxVfs, InMemoryBoxVfs};
use flm_vcs::{
    clone_repository_into_vfs,
    git_smart_http::{
        MAX_SMART_HTTP_RESPONSE_BYTES, ScopedLoopbackTestGuard, SmartHttpPolicy,
        negotiate_smart_http_clone, negotiate_smart_http_clone_with_policy, push_via_smart_http,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const OVERSIZE_EXTRA_BYTES: usize = 4096;

#[test]
fn test_l182d_p0_1_smart_http_blocks_ssrf_and_loopback_by_default() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    let accepted = Arc::new(AtomicUsize::new(0));
    let accepted_bg = Arc::clone(&accepted);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let accept_thread = std::thread::spawn(move || -> Result<(), std::io::Error> {
        while !stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    accepted_bg.fetch_add(1, Ordering::AcqRel);
                    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")?;
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    });

    let blocked_urls = [
        format!("http://127.0.0.1:{port}/victim/repo.git"),
        format!("http://localhost:{port}/victim/repo.git"),
        format!("http://[::1]:{port}/victim/repo.git"),
        "http://[::ffff:127.0.0.1]:8080/victim/repo.git".to_owned(),
        "http://169.254.169.254/latest/meta-data".to_owned(),
        "http://10.0.0.1/internal/repo.git".to_owned(),
        "http://172.16.0.1/internal/repo.git".to_owned(),
        "http://192.168.1.1/internal/repo.git".to_owned(),
        "http://100.64.0.1/cgnat/repo.git".to_owned(),
        "http://[fc00::1]/ula/repo.git".to_owned(),
        "http://[fe80::1]/linklocal/repo.git".to_owned(),
        "http://[64:ff9b::127.0.0.1]/nat64/repo.git".to_owned(),
        "http://[2002:7f00:1::]/6to4/repo.git".to_owned(),
        "http://[2001:0000::1]/teredo/repo.git".to_owned(),
        "http://0.0.0.0/unspec/repo.git".to_owned(),
        "http://2130706433/dword/repo.git".to_owned(),
    ];

    let vfs: Arc<dyn BoxVfs> = Arc::new(InMemoryBoxVfs::new("/workspace"));
    let mut sample_files = BTreeMap::new();
    sample_files.insert("README.md".to_owned(), b"demo\n".to_vec());

    for url in &blocked_urls {
        let clone_err = negotiate_smart_http_clone(url, None).err().ok_or_else(|| {
            format!("SSRF URL '{url}' must be rejected by negotiate_smart_http_clone")
        })?;
        assert!(
            clone_err.to_string().contains("SSRF") || clone_err.to_string().contains("blocked"),
            "expected SSRF rejection for '{url}', got: {clone_err}"
        );

        let vfs_clone_err =
            clone_repository_into_vfs(url, "/workspace/out", None, Arc::clone(&vfs))
                .err()
                .ok_or_else(|| {
                    format!("SSRF URL '{url}' must be rejected by clone_repository_into_vfs")
                })?;
        assert!(
            vfs_clone_err.to_string().contains("SSRF")
                || vfs_clone_err.to_string().contains("blocked"),
            "expected SSRF rejection for '{url}' in clone_repository_into_vfs, got: {vfs_clone_err}"
        );

        let push_err = push_via_smart_http(url, &sample_files, "msg")
            .err()
            .ok_or_else(|| format!("SSRF URL '{url}' must be rejected by push_via_smart_http"))?;
        assert!(
            push_err.to_string().contains("SSRF") || push_err.to_string().contains("blocked"),
            "expected SSRF rejection for '{url}' in push_via_smart_http, got: {push_err}"
        );
    }

    stop.store(true, Ordering::Release);
    match accept_thread.join() {
        Ok(res) => res?,
        Err(payload) => return Err(format!("accept thread panicked: {payload:?}").into()),
    }
    assert_eq!(
        accepted.load(Ordering::Acquire),
        0,
        "loopback listener must receive ZERO TCP connections under default Strict SSRF policy"
    );
    Ok(())
}

#[test]
fn test_l182d_p0_1_smart_http_rejects_crlf_and_control_injection() -> TestResult {
    let malicious_urls = [
        "http://example.org/repo\r\nX-Injected: yes",
        "http://example.org/repo\nX-Injected: yes",
        "http://example.org/repo\0null",
        "http://evil\r\nHost: victim.local/repo",
        "http://user:pass@example.org/repo.git",
        "http://example.org\\evil/repo.git",
        "http://example.org:0/repo.git",
    ];

    for url in &malicious_urls {
        let err = negotiate_smart_http_clone_with_policy(url, None, SmartHttpPolicy::Strict)
            .err()
            .ok_or_else(|| format!("malicious URL '{url:?}' must be rejected"))?;
        let msg = err.to_string();
        assert!(
            msg.contains("forbidden") || msg.contains("invalid") || msg.contains("non-zero"),
            "expected strict syntax/CRLF rejection for '{url:?}', got: {msg}"
        );
    }
    Ok(())
}

#[test]
fn test_l182d_p0_1_smart_http_enforces_max_response_bytes_cap() -> TestResult {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let total_payload = MAX_SMART_HTTP_RESPONSE_BYTES.saturating_add(OVERSIZE_EXTRA_BYTES);

    let server_thread = std::thread::spawn(move || -> Result<(), std::io::Error> {
        let (mut stream, _peer) = listener.accept()?;
        let mut req_buf = [0_u8; 1024];
        let _bytes_read = stream.read(&mut req_buf)?;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {total_payload}\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(header.as_bytes()).is_err() {
            return Ok(());
        }
        let chunk = vec![b'A'; STREAM_CHUNK_BYTES];
        let mut sent = 0usize;
        while sent < total_payload {
            let to_send = (total_payload - sent).min(chunk.len());
            if let Some(slice) = chunk.get(..to_send) {
                if stream.write_all(slice).is_err() {
                    break;
                }
                sent = sent.saturating_add(to_send);
            } else {
                break;
            }
        }
        Ok(())
    });

    let _loopback_guard = ScopedLoopbackTestGuard::allow_port(port);
    let url = format!("http://127.0.0.1:{port}/oversize/repo.git");
    let err = negotiate_smart_http_clone(&url, None)
        .err()
        .ok_or("oversized Smart-HTTP response must fail loudly")?;
    let msg = err.to_string();
    assert!(
        msg.contains("exceeded maximum allowed size"),
        "expected bounded-read overflow error, got: {msg}"
    );
    match server_thread.join() {
        Ok(res) => res?,
        Err(payload) => return Err(format!("oversize server thread panicked: {payload:?}").into()),
    }
    Ok(())
}
