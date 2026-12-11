#![forbid(unsafe_code)]
//! Bounded HTTP/1.1 + rustls transport helpers for [`super::reverse_tunnel::ReverseMcpTunnelClient`] (`SEC-03`).

use super::{
    error::McpError,
    reverse_tunnel::{MAX_TUNNEL_HTTP_RESPONSE_BYTES, cfg_err, transport_err},
};

pub(super) fn validate_tunnel_auth_token(server_id: &str, token: &str) -> Result<(), McpError> {
    if token.trim().is_empty() || token.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(cfg_err(
            server_id,
            "auth_token must be non-empty and must not contain whitespace or CR/LF/NUL characters",
        ));
    }
    Ok(())
}

pub(super) fn parse_hub_authority(
    server_id: &str,
    url: &str,
) -> Result<(bool, String, String, String), McpError> {
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' contains forbidden whitespace or control characters"),
        ));
    }
    let (use_tls, after_scheme, default_port) = if let Some(rest) = url.strip_prefix("http://") {
        (false, rest, 80_u16)
    } else if let Some(rest) = url.strip_prefix("https://") {
        (true, rest, 443_u16)
    } else {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' must start with http:// or https://"),
        ));
    };
    if after_scheme.contains('\\') {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' contains forbidden backslash character"),
        ));
    }
    let authority = after_scheme
        .split_once(['/', '?', '#'])
        .map_or(after_scheme, |(a, _)| a);
    if authority.is_empty() || authority.contains('@') {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' has an empty or invalid authority"),
        ));
    }
    let (tls_host, port) = if authority.contains(']') || authority.starts_with('[') {
        if !authority.starts_with('[') {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has malformed IPv6 brackets"),
            ));
        }
        let Some(close_idx) = authority.find(']') else {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has unterminated IPv6 bracket"),
            ));
        };
        let host_v6 = &authority[1..close_idx];
        if host_v6.is_empty() {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has empty IPv6 literal"),
            ));
        }
        if let Err(v6_err) = host_v6.parse::<std::net::Ipv6Addr>() {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has invalid IPv6 literal: {v6_err}"),
            ));
        }
        let tail = &authority[close_idx + 1..];
        let p = if tail.is_empty() {
            default_port
        } else if let Some(port_str) = tail.strip_prefix(':') {
            parse_nonzero_u16_port(server_id, url, port_str)?
        } else {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has trailing characters after IPv6 literal"),
            ));
        };
        (host_v6.to_owned(), p)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        if h.is_empty() || h.contains(':') || h.contains('[') {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has invalid host before port"),
            ));
        }
        let p = parse_nonzero_u16_port(server_id, url, port_str)?;
        (h.to_owned(), p)
    } else {
        if authority.contains('[') {
            return Err(cfg_err(
                server_id,
                format!("hub URL '{url}' has invalid host"),
            ));
        }
        (authority.to_owned(), default_port)
    };
    let connect_addr = if tls_host.contains(':') {
        format!("[{tls_host}]:{port}")
    } else {
        format!("{tls_host}:{port}")
    };
    if flm_config::ssrf::is_ssrf_metadata_hostname(&tls_host) {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' targets blocked cloud metadata hostname '{tls_host}'"),
        ));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(&tls_host)
        && flm_config::ssrf::is_ssrf_blocked_ip_ext(&ip, true, true)
    {
        return Err(cfg_err(
            server_id,
            format!("hub URL '{url}' targets blocked SSRF IP '{ip}'"),
        ));
    }
    Ok((use_tls, tls_host, connect_addr, authority.to_owned()))
}

fn parse_nonzero_u16_port(server_id: &str, url: &str, port_str: &str) -> Result<u16, McpError> {
    let parsed = port_str
        .parse::<u16>()
        .map_err(|e| cfg_err(server_id, format!("invalid port in '{url}': {e}")))?;
    if parsed == 0 {
        return Err(cfg_err(
            server_id,
            format!("port in '{url}' must be in 1..=65535"),
        ));
    }
    Ok(parsed)
}

pub(super) async fn open_tunnel_stream(
    server_id: &str,
    use_tls: bool,
    tls_host: &str,
    connect_addr: &str,
) -> Result<crate::tools::http::client::HttpStream, McpError> {
    if flm_config::ssrf::is_ssrf_metadata_hostname(tls_host) {
        return Err(cfg_err(
            server_id,
            format!("blocked tunnel connection to metadata hostname '{tls_host}'"),
        ));
    }
    let resolved_addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host(connect_addr)
        .await
        .map_err(|e| transport_err(server_id, e))?
        .collect();
    if resolved_addrs.is_empty() {
        return Err(transport_err(
            server_id,
            format!("DNS lookup returned no addresses for '{connect_addr}'"),
        ));
    }
    for sock_addr in &resolved_addrs {
        if flm_config::ssrf::is_ssrf_blocked_ip_ext(&sock_addr.ip(), true, true) {
            return Err(cfg_err(
                server_id,
                format!(
                    "SSRF protection blocked reverse tunnel target '{connect_addr}' resolved IP '{}'",
                    sock_addr.ip()
                ),
            ));
        }
    }
    let tcp = tokio::net::TcpStream::connect(&resolved_addrs[..])
        .await
        .map_err(|e| transport_err(server_id, e))?;
    if use_tls {
        let connector =
            tokio_rustls::TlsConnector::from(crate::tools::http::client::get_tls_config());
        let server_name =
            rustls::pki_types::ServerName::try_from(tls_host.to_owned()).map_err(|e| {
                cfg_err(
                    server_id,
                    format!("invalid TLS server name '{tls_host}': {e}"),
                )
            })?;
        let tls_stream = connector
            .connect(server_name, tcp)
            .await
            .map_err(|e| transport_err(server_id, format!("TLS handshake failed: {e}")))?;
        Ok(crate::tools::http::client::HttpStream::Tls(Box::new(
            tls_stream,
        )))
    } else {
        Ok(crate::tools::http::client::HttpStream::Plain(tcp))
    }
}

pub(super) async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    server_id: &str,
    reader: &mut R,
    line: &mut String,
    max_bytes: u64,
) -> Result<usize, McpError> {
    use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _};

    let n = reader
        .take(max_bytes + 1)
        .read_line(line)
        .await
        .map_err(|e| transport_err(server_id, e))?;
    let exceeded = match u64::try_from(n) {
        Ok(len_u64) => len_u64 > max_bytes,
        Err(conv_err) => {
            tracing::warn!(error = %conv_err, "tunnel frame length exceeded u64");
            true
        }
    };
    if exceeded {
        return Err(transport_err(
            server_id,
            format!("reverse tunnel frame exceeded maximum {max_bytes} bytes"),
        ));
    }
    Ok(n)
}

pub(super) fn parse_strict_http_status(
    server_id: &str,
    status_line: &str,
) -> Result<u16, McpError> {
    let mut parts = status_line.split_whitespace();
    let Some(proto) = parts.next() else {
        return Err(McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: "empty HTTP status line".to_owned(),
        });
    };
    if !proto.starts_with("HTTP/1.") {
        return Err(McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: format!("invalid HTTP status protocol '{proto}'"),
        });
    }
    let Some(code_str) = parts.next() else {
        return Err(McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: format!("missing HTTP status code in '{}'", status_line.trim()),
        });
    };
    code_str
        .parse::<u16>()
        .map_err(|e| McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: format!("malformed HTTP status code '{code_str}': {e}"),
        })
}

pub(super) struct TunnelHttpPostParams<'a> {
    pub(super) server_id: &'a str,
    pub(super) use_tls: bool,
    pub(super) tls_host: &'a str,
    pub(super) connect_addr: &'a str,
    pub(super) host_header: &'a str,
    pub(super) path: &'a str,
    pub(super) auth_token: Option<&'a str>,
    pub(super) json_body: &'a str,
}

pub(super) async fn http_post_json(params: TunnelHttpPostParams<'_>) -> Result<String, McpError> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let TunnelHttpPostParams {
        server_id,
        use_tls,
        tls_host,
        connect_addr,
        host_header,
        path,
        auth_token,
        json_body,
    } = params;

    if let Some(tok) = auth_token {
        validate_tunnel_auth_token(server_id, tok)?;
    }
    let mut stream = open_tunnel_stream(server_id, use_tls, tls_host, connect_addr).await?;
    let auth_hdr =
        auth_token.map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{auth_hdr}\r\n",
        json_body.len()
    );
    stream
        .write_all(head.as_bytes())
        .await
        .map_err(|e| transport_err(server_id, e))?;
    stream
        .write_all(json_body.as_bytes())
        .await
        .map_err(|e| transport_err(server_id, e))?;
    stream
        .flush()
        .await
        .map_err(|e| transport_err(server_id, e))?;
    let mut buf = Vec::new();
    let read_len = (&mut stream)
        .take(MAX_TUNNEL_HTTP_RESPONSE_BYTES + 1)
        .read_to_end(&mut buf)
        .await
        .map_err(|e| transport_err(server_id, e))?;
    let exceeded = match u64::try_from(read_len) {
        Ok(n) => n > MAX_TUNNEL_HTTP_RESPONSE_BYTES,
        Err(conv_err) => {
            tracing::warn!(error = %conv_err, "tunnel HTTP response exceeded u64");
            true
        }
    };
    if exceeded {
        return Err(transport_err(
            server_id,
            format!(
                "reverse tunnel HTTP response from {path} exceeded {MAX_TUNNEL_HTTP_RESPONSE_BYTES} bytes"
            ),
        ));
    }
    let raw = String::from_utf8_lossy(&buf).into_owned();
    let (headers, body) = raw
        .split_once("\r\n\r\n")
        .or_else(|| raw.split_once("\n\n"))
        .ok_or_else(|| McpError::ProtocolError {
            server_id: server_id.to_owned(),
            reason: format!("missing HTTP header delimiter in response from {path}"),
        })?;
    let first_line = headers.lines().next().unwrap_or("");
    let status = parse_strict_http_status(server_id, first_line)?;
    if !(200..300).contains(&status) {
        return Err(transport_err(
            server_id,
            format!("HTTP {status} from {path}: {body}"),
        ));
    }
    Ok(body.trim().to_owned())
}
