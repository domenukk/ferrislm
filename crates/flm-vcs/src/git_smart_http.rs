//! Git Smart-HTTP (`git-upload-pack` and `git-receive-pack`) protocol implementation,
//! negotiation, and in-memory test server.

use std::{
    cell::Cell,
    collections::BTreeMap,
    net::{SocketAddr, ToSocketAddrs},
    time::Duration,
};

use crate::{
    engine::VcsError,
    ssh_transport_pack::{build_packv2_from_files, unpack_git_packv2_to_files},
    ssh_wire_keys::{find_subslice, hex_sha1, io_err},
};

/// Maximum permitted HTTP response size (32 MiB) when reading from a Smart-HTTP Git remote.
pub const MAX_SMART_HTTP_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum permitted Smart-HTTP body payload size (`32 MiB`), aliased for packfile transport callers.
pub const MAX_GIT_HTTP_BODY_BYTES: usize = MAX_SMART_HTTP_RESPONSE_BYTES;
const MAX_GIT_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_CHUNK_SIZE_HEX_DIGITS: usize = 16;
const PKT_LEN_HEX_BYTES: usize = 4;
const SHA1_HEX_BYTES: usize = 40;
const CRLF_BYTES: &[u8] = b"\r\n";
const HEADER_END_BYTES: &[u8] = b"\r\n\r\n";

fn invalid_op(detail: impl Into<String>) -> VcsError {
    VcsError::InvalidOperation {
        detail: detail.into(),
    }
}
const SCHEME_HTTPS: &str = "https://";
const SCHEME_HTTP: &str = "http://";
const DEFAULT_HTTPS_PORT: u16 = 443;
const DEFAULT_HTTP_PORT: u16 = 80;
const SMART_HTTP_IO_TIMEOUT_SECS: u64 = 8;
const SMART_HTTP_CONNECT_TIMEOUT_SECS: u64 = 8;
const HTTP_STATUS_OK: u16 = 200;
const HTTP_STATUS_INTERNAL_ERROR: u16 = 500;
const HTTP_METHOD_GET: &str = "GET";
const HTTP_METHOD_POST: &str = "POST";
const CONTENT_TYPE_UPLOAD_PACK_ADV: &str = "application/x-git-upload-pack-advertisement";
const CONTENT_TYPE_UPLOAD_PACK_REQ: &str = "application/x-git-upload-pack-request";
const CONTENT_TYPE_RECEIVE_PACK_REQ: &str = "application/x-git-receive-pack-request";
const ASCII_CONTROL_LIMIT: u8 = 0x20;
const ASCII_DEL_BYTE: u8 = 0x7f;

/// Outbound SSRF network policy for Git Smart-HTTP connections (`P0-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmartHttpPolicy {
    /// Default production policy: rejects all loopback, link-local, metadata, RFC1918 private,
    /// ULA, CGNAT, IPv4-mapped/transition IPv6, multicast, and unspecified hosts and resolved IPs.
    #[default]
    Strict,
    /// Test-only loopback opt-in permitting loopback connections exclusively to a single `port`.
    #[doc(hidden)]
    AllowLoopbackPortForTest(u16),
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_TEST_LOOPBACK_PORT: Cell<Option<u16>> = const { Cell::new(None) };
}

/// Scoped RAII guard enabling loopback Smart-HTTP connections exclusively to `port` on the
/// current thread for integration tests.
///
/// Production code never acquires this guard; default policy is always [`SmartHttpPolicy::Strict`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ScopedLoopbackTestGuard {
    previous: Option<u16>,
}

impl ScopedLoopbackTestGuard {
    /// Allows loopback Smart-HTTP connections exclusively to `port` on the current thread
    /// until this guard is dropped.
    #[must_use]
    pub fn allow_port(port: u16) -> Self {
        let previous = THREAD_TEST_LOOPBACK_PORT.with(|slot| slot.replace(Some(port)));
        Self { previous }
    }
}

impl Drop for ScopedLoopbackTestGuard {
    fn drop(&mut self) {
        THREAD_TEST_LOOPBACK_PORT.with(|slot| slot.set(self.previous));
    }
}

fn active_default_policy() -> SmartHttpPolicy {
    THREAD_TEST_LOOPBACK_PORT.with(|slot| {
        slot.get().map_or(
            SmartHttpPolicy::Strict,
            SmartHttpPolicy::AllowLoopbackPortForTest,
        )
    })
}

/// Shared working-tree map managed by [`spawn_loopback_smart_http_git_server`].
pub type SharedRemoteFileMap = std::sync::Arc<std::sync::Mutex<BTreeMap<String, Vec<u8>>>>;

/// Builds a Git Smart-HTTP `info/refs?service=git-upload-pack` pkt-line advertisement payload
/// for a commit `head_sha`.
#[must_use]
pub fn build_smart_http_info_refs_advertisement(head_sha: &[u8; 20]) -> Vec<u8> {
    let head_hex = hex_sha1(head_sha);
    let svc_line = "# service=git-upload-pack\n";
    let ref_line = format!(
        "{head_hex} HEAD\0ofs-delta side-band-64k multi_ack {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    let main_line = format!("{head_hex} refs/heads/main\n");
    format!(
        "{:04x}{svc_line}0000{:04x}{ref_line}{:04x}{main_line}0000",
        svc_line.len() + 4,
        ref_line.len() + 4,
        main_line.len() + 4
    )
    .into_bytes()
}

/// Parses a Git Smart-HTTP `info/refs?service=git-upload-pack` pkt-line advertisement and
/// returns the 40-character hexadecimal SHA-1 of the advertised `HEAD` / primary ref.
///
/// # Errors
///
/// Returns [`VcsError`] if the payload is not a valid Git Smart-HTTP `pkt-line` advertisement.
pub fn parse_smart_http_info_refs(adv_bytes: &[u8]) -> Result<String, VcsError> {
    let mut cur = 0usize;
    while let Some(len_end) = cur.checked_add(PKT_LEN_HEX_BYTES) {
        let Some(Ok(len_str)) = adv_bytes.get(cur..len_end).map(std::str::from_utf8) else {
            break;
        };
        if len_str == "0000" {
            cur = len_end;
            continue;
        }
        let Ok(pkt_len) = usize::from_str_radix(len_str, 16) else {
            break;
        };
        let Some(pkt_end) = (pkt_len >= PKT_LEN_HEX_BYTES)
            .then(|| cur.checked_add(pkt_len))
            .flatten()
        else {
            break;
        };
        let Some(body) = adv_bytes.get(len_end..pkt_end) else {
            break;
        };
        cur = pkt_end;
        if !body.starts_with(b"#")
            && let Some(Ok(hex_candidate)) = body.get(..SHA1_HEX_BYTES).map(std::str::from_utf8)
            && hex_candidate.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Ok(hex_candidate.to_ascii_lowercase());
        }
    }
    Err(invalid_op(
        "Smart-HTTP response is not a valid git-upload-pack pkt-line ref advertisement",
    ))
}

/// Constructs a Git Smart-HTTP `application/x-git-upload-pack-request` pkt-line negotiation body.
#[must_use]
pub fn build_smart_http_upload_pack_request(want_sha_hex: &str) -> Vec<u8> {
    let want_line = format!(
        "want {want_sha_hex} ofs-delta {}\n",
        crate::GIT_AGENT_CAPABILITY
    );
    format!("{:04x}{want_line}00000009done\n", want_line.len() + 4).into_bytes()
}

static TRUSTED_SMART_HTTP_ROOT_CERTS: std::sync::OnceLock<std::sync::Mutex<Vec<Vec<u8>>>> =
    std::sync::OnceLock::new();

/// Registers an additional trusted root CA certificate (DER-encoded) for Smart-HTTP `rustls` TLS connections (`L166.B.4`).
pub fn register_smart_http_trusted_root_cert_der(cert_der: Vec<u8>) {
    let lock = TRUSTED_SMART_HTTP_ROOT_CERTS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if !guard.iter().any(|c| c == &cert_der) {
        guard.push(cert_der);
    }
}

#[derive(Debug, Clone)]
struct ParsedHttpEndpoint {
    #[cfg(not(target_arch = "wasm32"))]
    is_tls: bool,
    host: String,
    port: u16,
    host_header: String,
    path_prefix: String,
}

impl ParsedHttpEndpoint {
    #[cfg(not(target_arch = "wasm32"))]
    const fn use_rustls(&self) -> bool {
        self.is_tls
    }
}

fn contains_forbidden_header_ctrl(value: &str) -> bool {
    value
        .bytes()
        .any(|b| b < ASCII_CONTROL_LIMIT || b == ASCII_DEL_BYTE)
}

fn contains_forbidden_http_ctrl_or_ws(value: &str) -> bool {
    contains_forbidden_header_ctrl(value) || value.bytes().any(|b| b.is_ascii_whitespace())
}

fn validate_http_request_parts(
    method: &str,
    path: &str,
    host_header: &str,
    content_type: Option<&str>,
) -> Result<(), VcsError> {
    for (label, val) in [("request method", method), ("Host header", host_header)] {
        if val.is_empty() || contains_forbidden_http_ctrl_or_ws(val) {
            return Err(invalid_op(format!(
                "Smart-HTTP {label} contains forbidden control or whitespace"
            )));
        }
    }
    if path.is_empty() || !path.starts_with('/') || contains_forbidden_http_ctrl_or_ws(path) {
        return Err(invalid_op(
            "Smart-HTTP request path contains forbidden control or whitespace",
        ));
    }
    if content_type.is_some_and(contains_forbidden_header_ctrl) {
        return Err(invalid_op(
            "Smart-HTTP Content-Type header contains forbidden control chars",
        ));
    }
    Ok(())
}

/// Validates that an HTTP/HTTPS Git remote URL has no CR/LF, NUL, control characters,
/// whitespace, userinfo (`@`), or malformed host/port authority (`P0-1`).
///
/// # Errors
///
/// Returns [`VcsError::InvalidOperation`] if `url` is an HTTP/HTTPS URL containing forbidden
/// control characters or malformed authority syntax.
pub fn validate_http_url_syntax(url: &str) -> Result<(), VcsError> {
    let _parsed = try_parse_http_endpoint(url)?;
    Ok(())
}

fn parse_non_zero_port(port_str: &str) -> Result<u16, VcsError> {
    let parsed_port = port_str.parse::<u16>().map_err(|err| {
        invalid_op(format!(
            "Smart-HTTP URL has invalid port '{port_str}': {err}"
        ))
    })?;
    if parsed_port == 0 {
        return Err(invalid_op("Smart-HTTP URL port must be non-zero"));
    }
    Ok(parsed_port)
}

fn parse_authority_host_port(
    authority: &str,
    default_port: u16,
) -> Result<(String, u16, String), VcsError> {
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('?')
        || authority.contains('#')
        || contains_forbidden_http_ctrl_or_ws(authority)
    {
        return Err(invalid_op(
            "Smart-HTTP URL authority is empty or contains forbidden characters",
        ));
    }

    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6_host, tail)) = after_open.split_once(']') else {
            return Err(invalid_op(
                "Smart-HTTP URL has unclosed IPv6 bracket in authority",
            ));
        };
        if ipv6_host.is_empty()
            || ipv6_host.contains('[')
            || ipv6_host.contains(']')
            || contains_forbidden_http_ctrl_or_ws(ipv6_host)
        {
            return Err(invalid_op(
                "Smart-HTTP URL contains invalid IPv6 host literal",
            ));
        }
        let port = if tail.is_empty() {
            default_port
        } else if let Some(port_str) = tail.strip_prefix(':') {
            parse_non_zero_port(port_str)?
        } else {
            return Err(invalid_op(
                "Smart-HTTP URL has trailing garbage after IPv6 host literal",
            ));
        };
        return Ok((ipv6_host.to_owned(), port, format!("[{ipv6_host}]:{port}")));
    }

    if authority.contains('[') || authority.contains(']') {
        return Err(invalid_op(
            "Smart-HTTP URL authority contains stray brackets",
        ));
    }

    let (host, port) = match authority.rsplit_once(':') {
        Some((h, port_str)) => {
            if h.is_empty() || h.contains(':') {
                return Err(invalid_op(
                    "Smart-HTTP URL authority has malformed host:port syntax",
                ));
            }
            (h.to_owned(), parse_non_zero_port(port_str)?)
        }
        None => (authority.to_owned(), default_port),
    };
    let host_header = format!("{host}:{port}");
    Ok((host, port, host_header))
}

fn try_parse_http_endpoint(url: &str) -> Result<Option<ParsedHttpEndpoint>, VcsError> {
    let (is_tls, rest) = if let Some(r) = url.strip_prefix(SCHEME_HTTPS) {
        (true, r)
    } else if let Some(r) = url.strip_prefix(SCHEME_HTTP) {
        (false, r)
    } else {
        return Ok(None);
    };

    if contains_forbidden_http_ctrl_or_ws(url) {
        return Err(invalid_op(
            "Smart-HTTP URL contains forbidden CR/LF, NUL, control, or whitespace characters"
                .to_owned(),
        ));
    }

    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let default_port = if is_tls {
        DEFAULT_HTTPS_PORT
    } else {
        DEFAULT_HTTP_PORT
    };
    let (host, port, host_header) = parse_authority_host_port(authority, default_port)?;

    if path.contains('?') || path.contains('#') || path.contains('\\') {
        return Err(invalid_op(
            "Smart-HTTP repository base URL path contains forbidden query, fragment, or backslash"
                .to_owned(),
        ));
    }

    let clean_path = path.trim_start_matches('/').trim_end_matches('/');
    let path_prefix = if clean_path.is_empty() {
        String::new()
    } else {
        format!("/{clean_path}")
    };
    Ok(Some(ParsedHttpEndpoint {
        #[cfg(not(target_arch = "wasm32"))]
        is_tls,
        host,
        port,
        host_header,
        path_prefix,
    }))
}

fn validate_resolved_ip_against_ssrf(
    host: &str,
    addr: &SocketAddr,
    policy: SmartHttpPolicy,
) -> Result<(), VcsError> {
    let allow_loopback =
        matches!(policy, SmartHttpPolicy::AllowLoopbackPortForTest(p) if addr.port() == p);
    let ip = addr.ip();
    let blocked = if allow_loopback {
        flm_config::ssrf::is_ssrf_blocked_ip_with_options(&ip, true)
    } else {
        flm_config::ssrf::is_non_global_ip(&ip)
    };
    if blocked {
        return Err(invalid_op(format!(
            "Smart-HTTP SSRF policy blocked resolved address {addr} for host '{host}'"
        )));
    }
    Ok(())
}

fn resolve_and_validate_socket_addrs(
    ep: &ParsedHttpEndpoint,
    policy: SmartHttpPolicy,
) -> Result<Vec<SocketAddr>, VcsError> {
    let allow_loopback =
        matches!(policy, SmartHttpPolicy::AllowLoopbackPortForTest(p) if ep.port == p);
    let normalized_host = ep.host.trim().trim_end_matches('.').to_ascii_lowercase();
    if normalized_host.is_empty() || flm_config::ssrf::is_ssrf_metadata_hostname(&normalized_host) {
        return Err(invalid_op(format!(
            "Smart-HTTP SSRF policy blocked host '{}'",
            ep.host
        )));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(&normalized_host) {
        let pinned = SocketAddr::new(ip, ep.port);
        validate_resolved_ip_against_ssrf(&ep.host, &pinned, policy)?;
        return Ok(vec![pinned]);
    }
    let is_plain_localhost = normalized_host == flm_config::ssrf::HOST_LOCALHOST;
    if !(allow_loopback && is_plain_localhost)
        && flm_config::ssrf::is_ssrf_blocked_hostname(&normalized_host)
    {
        return Err(invalid_op(format!(
            "Smart-HTTP SSRF policy blocked hostname '{}'",
            ep.host
        )));
    }
    let resolved: Vec<SocketAddr> = (ep.host.as_str(), ep.port)
        .to_socket_addrs()
        .map_err(|err| io_err(&ep.host_header, &err))?
        .collect();
    if resolved.is_empty() {
        return Err(invalid_op(format!(
            "Smart-HTTP DNS returned no addresses for '{}'",
            ep.host_header
        )));
    }
    for addr in &resolved {
        if addr.port() != ep.port {
            return Err(invalid_op(format!(
                "Smart-HTTP DNS returned unexpected port {} (expected {})",
                addr.port(),
                ep.port
            )));
        }
        validate_resolved_ip_against_ssrf(&ep.host, addr, policy)?;
    }
    Ok(resolved)
}

fn connect_pinned_socket(
    ep: &ParsedHttpEndpoint,
    addrs: &[SocketAddr],
) -> Result<std::net::TcpStream, VcsError> {
    let timeout = Duration::from_secs(SMART_HTTP_CONNECT_TIMEOUT_SECS);
    let mut last_err: Option<std::io::Error> = None;
    for &addr in addrs {
        match std::net::TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                tracing::trace!(error = %err, %addr, host = %ep.host_header, "Smart-HTTP connect attempt failed");
                last_err = Some(err);
            }
        }
    }
    match last_err {
        Some(err) => Err(io_err(&ep.host_header, &err)),
        None => Err(invalid_op(format!(
            "Smart-HTTP had no validated socket addresses for '{}'",
            ep.host_header
        ))),
    }
}

fn read_bounded_http_response<R: std::io::Read>(
    reader: &mut R,
    endpoint_label: &str,
    max_bytes: usize,
    allow_eof_err_with_data: bool,
) -> Result<Vec<u8>, VcsError> {
    use std::io::Read as _;
    let read_cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX - 1)
        .saturating_add(1);
    let mut resp = Vec::new();
    let mut limited = reader.take(read_cap);
    if let Err(err) = limited.read_to_end(&mut resp)
        && (!allow_eof_err_with_data || resp.is_empty())
    {
        return Err(io_err(endpoint_label, &err));
    }
    if resp.len() > max_bytes {
        return Err(invalid_op(format!(
            "Smart-HTTP response from '{endpoint_label}' exceeded maximum allowed size of {max_bytes} bytes"
        )));
    }
    Ok(resp)
}

fn negotiate_smart_http_over_network(
    ep: &ParsedHttpEndpoint,
    info_refs_url: &str,
    upload_pack_url: &str,
    policy: SmartHttpPolicy,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    let info_path = format!("{}/info/refs?service=git-upload-pack", ep.path_prefix);
    let (status, adv_body) = smart_http_request(
        ep,
        HTTP_METHOD_GET,
        &info_path,
        Some(CONTENT_TYPE_UPLOAD_PACK_ADV),
        &[],
        policy,
    )?;
    if status != HTTP_STATUS_OK {
        return Err(invalid_op(format!(
            "Smart-HTTP GET {info_refs_url} failed with HTTP status {status}"
        )));
    }
    let head_sha = parse_smart_http_info_refs(&adv_body)?;
    let want_req = build_smart_http_upload_pack_request(&head_sha);
    let upload_path = format!("{}/git-upload-pack", ep.path_prefix);
    let (up_status, pack_resp) = smart_http_request(
        ep,
        HTTP_METHOD_POST,
        &upload_path,
        Some(CONTENT_TYPE_UPLOAD_PACK_REQ),
        &want_req,
        policy,
    )?;
    if up_status != HTTP_STATUS_OK {
        return Err(invalid_op(format!(
            "Smart-HTTP POST {upload_pack_url} failed with HTTP status {up_status}"
        )));
    }
    unpack_git_packv2_to_files(&pack_resp)
}

/// Negotiates a Git Smart-HTTP clone (`GET <url>/info/refs?service=git-upload-pack` +
/// `POST <url>/git-upload-pack`) over `vfs.http_get` routes or network HTTP / `rustls` HTTPS (`L166.B.4`).
///
/// Enforces [`SmartHttpPolicy::Strict`] in production (blocking loopback, private, metadata, and
/// transition IP targets) and rejects CRLF/control characters and oversized responses (`P0-1`).
///
/// # Errors
///
/// Returns [`VcsError`] if the remote URL fails validation or SSRF checks, is unreachable,
/// exceeds [`MAX_SMART_HTTP_RESPONSE_BYTES`], returns HTTP 404/error, or is not a valid Git repository.
pub fn negotiate_smart_http_clone(
    base_url: &str,
    vfs: Option<&dyn flm_box::BoxVfs>,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    negotiate_smart_http_clone_with_policy(base_url, vfs, active_default_policy())
}

fn check_max_body(len: usize, what: &str) -> Result<(), VcsError> {
    if len > MAX_GIT_HTTP_BODY_BYTES {
        return Err(invalid_op(format!(
            "Smart-HTTP {what} ({len} bytes) exceeds max {MAX_GIT_HTTP_BODY_BYTES}"
        )));
    }
    Ok(())
}

fn unpack_and_validate_files(pack: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    let files = unpack_git_packv2_to_files(pack)?;
    crate::git_clone::validate_remote_file_map(&files)?;
    Ok(files)
}

/// Negotiates a Git Smart-HTTP clone under an explicit [`SmartHttpPolicy`] (`P0-1`).
///
/// # Errors
///
/// Returns [`VcsError`] if URL syntax or SSRF policy rejects the endpoint, the response exceeds
/// [`MAX_SMART_HTTP_RESPONSE_BYTES`], or Git Smart-HTTP negotiation fails.
pub fn negotiate_smart_http_clone_with_policy(
    base_url: &str,
    vfs: Option<&dyn flm_box::BoxVfs>,
    policy: SmartHttpPolicy,
) -> Result<BTreeMap<String, Vec<u8>>, VcsError> {
    let clean_base = base_url.trim_end_matches('/');
    let parsed_ep = try_parse_http_endpoint(clean_base)?;
    let info_refs_url = format!("{clean_base}/info/refs?service=git-upload-pack");
    let upload_pack_url = format!("{clean_base}/git-upload-pack");

    // 1. Check VFS-registered Smart-HTTP routes (`info/refs?service=git-upload-pack` + `git-upload-pack`)
    if let Some(vfs_ref) = vfs {
        match vfs_ref.http_get(&info_refs_url) {
            Ok(adv_bytes) => {
                check_max_body(adv_bytes.len(), "advertisement")?;
                let head_sha = parse_smart_http_info_refs(&adv_bytes)?;
                let _want_req = build_smart_http_upload_pack_request(&head_sha);
                let pack_payload = match vfs_ref.http_get(&upload_pack_url) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        tracing::debug!(error = %err, "VFS upload-pack missing, trying clean_base");
                        vfs_ref.http_get(clean_base)?
                    }
                };
                return unpack_and_validate_files(&pack_payload);
            }
            Err(err) => tracing::trace!(error = %err, "VFS info/refs miss, trying base_url"),
        }
        match vfs_ref.http_get(base_url) {
            Ok(payload) => {
                check_max_body(payload.len(), "body")?;
                match unpack_git_packv2_to_files(&payload) {
                    Ok(pack_files) if !pack_files.is_empty() => {
                        crate::git_clone::validate_remote_file_map(&pack_files)?;
                        return Ok(pack_files);
                    }
                    Ok(_) => {}
                    Err(err) => tracing::trace!(error = %err, "payload is not raw PACKv2"),
                }
                match parse_smart_http_info_refs(&payload) {
                    Ok(head_sha) => {
                        let _want_req = build_smart_http_upload_pack_request(&head_sha);
                        let pack_payload = vfs_ref.http_get(&upload_pack_url)?;
                        return unpack_and_validate_files(&pack_payload);
                    }
                    Err(err) => tracing::trace!(error = %err, "payload is not info/refs"),
                }
                match serde_json::from_slice::<BTreeMap<String, String>>(&payload) {
                    Ok(file_map) if !file_map.is_empty() => {
                        let mapped: BTreeMap<String, Vec<u8>> = file_map
                            .into_iter()
                            .map(|(k, v)| (k, v.into_bytes()))
                            .collect();
                        crate::git_clone::validate_remote_file_map(&mapped)?;
                        return Ok(mapped);
                    }
                    Ok(_) => {}
                    Err(err) => tracing::trace!(error = %err, "payload is not JSON file map"),
                }
                return Err(invalid_op(format!(
                    "Remote URL '{base_url}' payload is neither a Git Smart-HTTP packfile nor a valid manifest"
                )));
            }
            Err(err) => tracing::debug!(error = %err, "VFS base_url lookup failed"),
        }
    }

    // 2. Perform live network HTTP / rustls HTTPS Smart-HTTP negotiation with SSRF validation
    if let Some(ref ep) = parsed_ep {
        return negotiate_smart_http_over_network(ep, &info_refs_url, &upload_pack_url, policy);
    }
    Err(invalid_op(format!(
        "Remote Git repository '{base_url}' is unreachable or not a valid Git repository"
    )))
}

/// Pushes working-copy `files` as a `PACKv2` stream to a Smart-HTTP `git-receive-pack` endpoint over HTTP or `rustls` HTTPS (`L166.B.4`).
///
/// # Errors
///
/// Returns [`VcsError`] if the remote URL fails validation or SSRF checks, is unreachable, or rejects the push.
pub fn push_via_smart_http(
    base_url: &str,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
) -> Result<String, VcsError> {
    push_via_smart_http_with_policy(base_url, files, commit_message, active_default_policy())
}

/// Pushes working-copy `files` as a `PACKv2` stream to a Smart-HTTP `git-receive-pack` endpoint
/// under an explicit [`SmartHttpPolicy`] (`P0-1`).
///
/// # Errors
///
/// Returns [`VcsError`] if the remote URL fails validation or SSRF checks, is unreachable, or rejects the push.
pub fn push_via_smart_http_with_policy(
    base_url: &str,
    files: &BTreeMap<String, Vec<u8>>,
    commit_message: &str,
    policy: SmartHttpPolicy,
) -> Result<String, VcsError> {
    let clean_base = base_url.trim_end_matches('/');
    let Some(ep) = try_parse_http_endpoint(clean_base)? else {
        return Err(invalid_op(format!(
            "Remote URL '{base_url}' is unreachable for Smart-HTTP git-receive-pack push"
        )));
    };
    let (commit_sha, pack_bytes) = build_packv2_from_files(files, commit_message)?;
    let commit_hex = hex_sha1(&commit_sha);

    let recv_path = format!("{}/git-receive-pack", ep.path_prefix);
    let (status, _resp) = smart_http_request(
        &ep,
        HTTP_METHOD_POST,
        &recv_path,
        Some(CONTENT_TYPE_RECEIVE_PACK_REQ),
        &pack_bytes,
        policy,
    )?;
    if status != HTTP_STATUS_OK {
        return Err(invalid_op(format!(
            "Smart-HTTP git-receive-pack push failed with HTTP status {status}"
        )));
    }
    Ok(commit_hex)
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body while strictly enforcing `max_bytes`
/// and checked offset arithmetic.
///
/// # Errors
///
/// Returns [`VcsError::InvalidOperation`] on malformed chunk headers, missing CRLF terminators,
/// integer overflow, truncated chunk payloads, or cumulative size exceeding `max_bytes`.
pub fn decode_chunked_http_body(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, VcsError> {
    let add = |a: usize, b: usize, msg: &str| a.checked_add(b).ok_or_else(|| invalid_op(msg));
    let mut out = Vec::new();
    let mut cur = 0usize;
    while let Some(rem) = raw.get(cur..) {
        if rem.is_empty() {
            return Err(invalid_op(
                "Truncated chunked HTTP response (missing 0-length chunk)",
            ));
        }
        let rel_end = find_subslice(rem, CRLF_BYTES).ok_or_else(|| {
            invalid_op("Malformed chunked HTTP response: missing chunk-size CRLF")
        })?;
        let line_end = add(cur, rel_end, "Chunked HTTP header offset overflow")?;
        let line_bytes = raw
            .get(cur..line_end)
            .ok_or_else(|| invalid_op("Chunked HTTP header slice out of bounds"))?;
        let line_str = std::str::from_utf8(line_bytes)
            .map_err(|err| invalid_op(format!("Malformed non-UTF-8 chunk-size line: {err}")))?;
        let hex_part = line_str.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() || hex_part.len() > MAX_CHUNK_SIZE_HEX_DIGITS {
            return Err(invalid_op(
                "Invalid or oversized HTTP chunk-size hex header",
            ));
        }
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|err| {
            invalid_op(format!("Invalid HTTP chunk-size hex '{hex_part}': {err}"))
        })?;
        cur = add(
            line_end,
            CRLF_BYTES.len(),
            "Chunked HTTP data start overflow",
        )?;
        if chunk_len == 0 {
            return Ok(out);
        }
        if chunk_len > max_bytes {
            return Err(invalid_op(format!(
                "Chunked HTTP chunk size {chunk_len} exceeds max {max_bytes}"
            )));
        }
        let next_out_len = add(out.len(), chunk_len, "Chunked HTTP body size overflow")?;
        if next_out_len > max_bytes {
            return Err(invalid_op(format!(
                "Chunked HTTP body exceeds max {max_bytes} bytes"
            )));
        }
        let data_end = add(cur, chunk_len, "Chunked HTTP payload end offset overflow")?;
        let chunk_data = raw
            .get(cur..data_end)
            .ok_or_else(|| invalid_op("Truncated chunked HTTP chunk payload"))?;
        let crlf_end = add(
            data_end,
            CRLF_BYTES.len(),
            "Chunked HTTP trailing CRLF overflow",
        )?;
        if raw.get(data_end..crlf_end) != Some(CRLF_BYTES) {
            return Err(invalid_op(
                "Malformed chunked HTTP response: missing trailing CRLF",
            ));
        }
        out.reserve(next_out_len.saturating_sub(out.len()));
        out.extend_from_slice(chunk_data);
        cur = crlf_end;
    }
    Ok(out)
}

fn parse_http_response(resp: &[u8]) -> Result<(u16, Vec<u8>), VcsError> {
    let hdr_end = find_subslice(resp, HEADER_END_BYTES)
        .ok_or_else(|| invalid_op("Malformed HTTP response from Smart-HTTP server"))?;
    if hdr_end > MAX_GIT_HTTP_HEADER_BYTES {
        return Err(invalid_op(format!(
            "Smart-HTTP response headers ({hdr_end} bytes) exceed max {MAX_GIT_HTTP_HEADER_BYTES}"
        )));
    }
    let hdr_str = String::from_utf8_lossy(resp.get(..hdr_end).unwrap_or(&[]));
    let status = hdr_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .map_or(HTTP_STATUS_INTERNAL_ERROR, |s| match s.parse::<u16>() {
            Ok(code) => code,
            Err(err) => {
                tracing::trace!(error = %err, "Failed parsing HTTP status code");
                HTTP_STATUS_INTERNAL_ERROR
            }
        });
    let mut is_chunked = false;
    for line in hdr_str.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        if key.eq_ignore_ascii_case("content-length") {
            let parsed_cl = v
                .trim()
                .parse::<usize>()
                .map_err(|err| invalid_op(format!("Invalid Smart-HTTP Content-Length: {err}")))?;
            check_max_body(parsed_cl, "Content-Length")?;
        } else if key.eq_ignore_ascii_case("transfer-encoding")
            && v.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
    }
    let body_start = hdr_end
        .checked_add(HEADER_END_BYTES.len())
        .ok_or_else(|| invalid_op("Smart-HTTP body offset overflow"))?;
    let raw_body = resp.get(body_start..).unwrap_or(&[]);
    let body = if is_chunked {
        decode_chunked_http_body(raw_body, MAX_GIT_HTTP_BODY_BYTES)?
    } else {
        check_max_body(raw_body.len(), "response body")?;
        raw_body.to_vec()
    };
    Ok((status, body))
}

fn exchange_smart_http_stream<S: std::io::Read + std::io::Write>(
    stream: &mut S,
    host_header: &str,
    full_req: &[u8],
    allow_eof_err_with_data: bool,
) -> Result<(u16, Vec<u8>), VcsError> {
    stream
        .write_all(full_req)
        .and_then(|()| stream.flush())
        .map_err(|e| io_err(host_header, &e))?;
    let resp = read_bounded_http_response(
        stream,
        host_header,
        MAX_SMART_HTTP_RESPONSE_BYTES,
        allow_eof_err_with_data,
    )?;
    parse_http_response(&resp)
}

fn smart_http_request(
    ep: &ParsedHttpEndpoint,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: &[u8],
    policy: SmartHttpPolicy,
) -> Result<(u16, Vec<u8>), VcsError> {
    validate_http_request_parts(method, path, &ep.host_header, content_type)?;
    let pinned_addrs = resolve_and_validate_socket_addrs(ep, policy)?;
    let tcp = connect_pinned_socket(ep, &pinned_addrs)?;
    let io_timeout = Duration::from_secs(SMART_HTTP_IO_TIMEOUT_SECS);
    if let Err(err) = tcp.set_read_timeout(Some(io_timeout)) {
        tracing::trace!(error = %err, "Failed setting Smart-HTTP read timeout");
    }
    if let Err(err) = tcp.set_write_timeout(Some(io_timeout)) {
        tracing::trace!(error = %err, "Failed setting Smart-HTTP write timeout");
    }
    let ct_header = content_type.map_or_else(String::new, |ct| format!("Content-Type: {ct}\r\n"));
    let mut full_req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: git/ferrislm\r\n{ct_header}Content-Length: {}\r\nConnection: close\r\n\r\n",
        ep.host_header,
        body.len()
    )
    .into_bytes();
    full_req.extend_from_slice(body);

    #[cfg(not(target_arch = "wasm32"))]
    if ep.use_rustls() {
        let mut root_store = rustls::RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        if let Some(lock) = TRUSTED_SMART_HTTP_ROOT_CERTS.get() {
            let guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for der in guard.iter() {
                if let Err(err) =
                    root_store.add(rustls_pki_types::CertificateDer::from(der.clone()))
                {
                    tracing::debug!(error = %err, "Failed adding custom root cert to Smart-HTTP store");
                }
            }
        }
        let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| invalid_op(format!("rustls protocol config error: {e}")))?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        let server_name = rustls_pki_types::ServerName::try_from(ep.host.clone())
            .map_err(|e| invalid_op(format!("invalid TLS server name '{}': {e}", ep.host)))?;
        let conn = rustls::ClientConnection::new(std::sync::Arc::new(client_cfg), server_name)
            .map_err(|e| invalid_op(format!("rustls ClientConnection init failed: {e}")))?;
        let mut tls_stream = rustls::StreamOwned::new(conn, tcp);
        return exchange_smart_http_stream(&mut tls_stream, &ep.host_header, &full_req, true);
    }

    let mut stream = tcp;
    exchange_smart_http_stream(&mut stream, &ep.host_header, &full_req, false)
}

mod loopback_server;

pub use loopback_server::spawn_loopback_smart_http_git_server;
#[cfg(all(not(target_arch = "wasm32"), any(test, debug_assertions)))]
pub use loopback_server::spawn_loopback_tls_smart_http_git_server;
