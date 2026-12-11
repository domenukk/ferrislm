// verification-level: V5
//! Comprehensive test suite for `http_fetch` agent tool with SSRF protection.
#![cfg(test)]

use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    str::FromStr,
};

use flm_agent::{
    DEFAULT_FALLBACK_CONTENT_TYPE, DEFAULT_HTTP_TIMEOUT, DEFAULT_MAX_FETCH_BYTES,
    DEFAULT_MAX_REDIRECTS, HostAllowlist, HttpFetchTool, MAX_FETCH_BYTES_LIMIT, ParsedUrl,
    Permission, Policy, Tool, ToolError, ToolName, ToolRegistry, is_allowed_content_type,
    is_ssrf_blocked_hostname, is_ssrf_blocked_ip, is_ssrf_blocked_ip_with_options,
    is_ssrf_blocked_ipv4, is_ssrf_blocked_ipv6, parse_alternative_ipv4, parse_ip_or_numeric_host,
    parse_raw_headers, resolve_redirect_url,
};
use serde_json::json;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

#[test]
fn test_ssrf_ipv4_loopback_and_unspecified() {
    // 127.0.0.0/8 loopback block
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::LOCALHOST));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(127, 0, 0, 2)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(127, 255, 255, 254)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(127, 1, 2, 3)));

    // 0.0.0.0/8 unspecified / current network
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::UNSPECIFIED));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(0, 0, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(0, 255, 255, 255)));

    // Broadcast 255.255.255.255
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::BROADCAST));
}

#[test]
fn test_ssrf_ipv4_private_rfc1918() {
    // 10.0.0.0/8
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(10, 0, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(10, 254, 1, 100)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(10, 255, 255, 255)));

    // 172.16.0.0/12
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(172, 16, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(172, 20, 10, 5)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(172, 31, 255, 254)));
    // 172.15 and 172.32 are public
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(172, 15, 255, 255)));
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(172, 32, 0, 1)));

    // 192.168.0.0/16
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 168, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 168, 1, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 168, 255, 254)));
    // 192.167 and 192.169 are public
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 167, 1, 1)));
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 169, 1, 1)));
}

#[test]
fn test_ssrf_ipv4_metadata_link_local_and_cgnat() {
    // 169.254.0.0/16 Link-Local and Cloud Metadata
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(169, 254, 169, 254)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(169, 254, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(169, 254, 255, 254)));

    // 100.64.0.0/10 CGNAT and Alibaba Metadata 100.100.100.200
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(100, 100, 100, 200)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(100, 64, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(100, 127, 255, 254)));

    // Documentation & benchmarking
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(192, 0, 2, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(198, 51, 100, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(203, 0, 113, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(198, 18, 0, 1)));

    // Multicast and Class E
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(224, 0, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(239, 255, 255, 255)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(240, 0, 0, 1)));
    assert!(is_ssrf_blocked_ipv4(Ipv4Addr::new(250, 1, 2, 3)));

    // Public IPs are NOT blocked
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(1, 1, 1, 1)));
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(8, 8, 8, 8)));
    assert!(!is_ssrf_blocked_ipv4(Ipv4Addr::new(93, 184, 216, 34)));
}

#[test]
fn test_ssrf_ipv6_ranges() {
    let loopback = Ipv6Addr::from_str("::1");
    let Ok(loopback_ip) = loopback else {
        panic!("failed to parse ::1");
    };
    assert!(is_ssrf_blocked_ipv6(loopback_ip));

    let unspecified = Ipv6Addr::from_str("::");
    let Ok(unspecified_ip) = unspecified else {
        panic!("failed to parse ::");
    };
    assert!(is_ssrf_blocked_ipv6(unspecified_ip));

    // Unique Local Addresses (fc00::/7)
    let ula1 = Ipv6Addr::from_str("fc00::1");
    let Ok(ula1_ip) = ula1 else {
        panic!("failed to parse fc00::1");
    };
    assert!(is_ssrf_blocked_ipv6(ula1_ip));

    let ula2 = Ipv6Addr::from_str("fd12:3456:789a::1");
    let Ok(ula2_ip) = ula2 else {
        panic!("failed to parse fd12:3456:789a::1");
    };
    assert!(is_ssrf_blocked_ipv6(ula2_ip));

    // Link-local (fe80::/10)
    let link_local = Ipv6Addr::from_str("fe80::1");
    let Ok(link_local_ip) = link_local else {
        panic!("failed to parse fe80::1");
    };
    assert!(is_ssrf_blocked_ipv6(link_local_ip));

    // Multicast (ff00::/8)
    let multicast = Ipv6Addr::from_str("ff02::1");
    let Ok(multicast_ip) = multicast else {
        panic!("failed to parse ff02::1");
    };
    assert!(is_ssrf_blocked_ipv6(multicast_ip));

    // Documentation (2001:db8::/32)
    let doc = Ipv6Addr::from_str("2001:db8::1");
    let Ok(doc_ip) = doc else {
        panic!("failed to parse 2001:db8::1");
    };
    assert!(is_ssrf_blocked_ipv6(doc_ip));

    // Public IPv6
    let public_v6 = Ipv6Addr::from_str("2606:4700:4700::1111");
    let Ok(public_v6_ip) = public_v6 else {
        panic!("failed to parse Cloudflare DNS IPv6");
    };
    assert!(!is_ssrf_blocked_ipv6(public_v6_ip));
}

#[test]
fn test_ssrf_ipv4_mapped_and_compatible_ipv6() {
    // IPv4-mapped loopback ::ffff:127.0.0.1
    let mapped_loopback = Ipv6Addr::from_str("::ffff:127.0.0.1");
    let Ok(mapped_loopback_ip) = mapped_loopback else {
        panic!("failed to parse mapped loopback");
    };
    assert!(is_ssrf_blocked_ipv6(mapped_loopback_ip));

    // IPv4-mapped hex loopback ::ffff:7f00:1
    let mapped_hex_loopback = Ipv6Addr::from_str("::ffff:7f00:1");
    let Ok(mapped_hex_loopback_ip) = mapped_hex_loopback else {
        panic!("failed to parse mapped hex loopback");
    };
    assert!(is_ssrf_blocked_ipv6(mapped_hex_loopback_ip));

    // IPv4-mapped metadata ::ffff:169.254.169.254
    let mapped_meta = Ipv6Addr::from_str("::ffff:169.254.169.254");
    let Ok(mapped_meta_ip) = mapped_meta else {
        panic!("failed to parse mapped metadata");
    };
    assert!(is_ssrf_blocked_ipv6(mapped_meta_ip));

    // IPv4-mapped private 10.0.0.1
    let mapped_private = Ipv6Addr::from_str("::ffff:10.0.0.1");
    let Ok(mapped_private_ip) = mapped_private else {
        panic!("failed to parse mapped private");
    };
    assert!(is_ssrf_blocked_ipv6(mapped_private_ip));

    // IPv4-mapped public IP 8.8.8.8 -> permitted
    let mapped_public = Ipv6Addr::from_str("::ffff:8.8.8.8");
    let Ok(mapped_public_ip) = mapped_public else {
        panic!("failed to parse mapped public");
    };
    assert!(!is_ssrf_blocked_ipv6(mapped_public_ip));

    // NAT64 prefix 64:ff9b::127.0.0.1
    let nat64_loopback = Ipv6Addr::from_str("64:ff9b::127.0.0.1");
    let Ok(nat64_loopback_ip) = nat64_loopback else {
        panic!("failed to parse nat64 loopback");
    };
    assert!(is_ssrf_blocked_ipv6(nat64_loopback_ip));
}

#[test]
fn test_ssrf_blocked_hostnames() {
    assert!(is_ssrf_blocked_hostname("localhost"));
    assert!(is_ssrf_blocked_hostname("localhost."));
    assert!(is_ssrf_blocked_hostname("foo.localhost"));
    assert!(is_ssrf_blocked_hostname("myhost.local"));
    assert!(is_ssrf_blocked_hostname("metadata.google.internal"));
    assert!(is_ssrf_blocked_hostname("foo.metadata.google.internal"));
    assert!(is_ssrf_blocked_hostname("metadata"));
    assert!(is_ssrf_blocked_hostname("instance-data"));
    assert!(is_ssrf_blocked_hostname("sub.instance-data"));
    assert!(is_ssrf_blocked_hostname("metadata.tencentyun.com"));
    assert!(is_ssrf_blocked_hostname("169.254.169.254"));
    assert!(is_ssrf_blocked_hostname("100.100.100.200"));
    assert!(is_ssrf_blocked_hostname(""));

    // Allowed public hostnames
    assert!(!is_ssrf_blocked_hostname("example.com"));
    assert!(!is_ssrf_blocked_hostname("api.github.com"));
    assert!(!is_ssrf_blocked_hostname("crates.io"));
}

#[test]
fn test_parse_alternative_numeric_ips() {
    // Decimal IP 2130706433 -> 127.0.0.1
    let dec_loop = parse_alternative_ipv4("2130706433");
    assert_eq!(dec_loop, Some(Ipv4Addr::LOCALHOST));
    if let Some(ip) = dec_loop {
        assert!(is_ssrf_blocked_ipv4(ip));
    }

    // Decimal IP 2852039166 -> 169.254.169.254
    let dec_meta = parse_alternative_ipv4("2852039166");
    assert_eq!(dec_meta, Some(Ipv4Addr::new(169, 254, 169, 254)));
    if let Some(ip) = dec_meta {
        assert!(is_ssrf_blocked_ipv4(ip));
    }

    // Hex IP 0x7f000001 -> 127.0.0.1
    let hex_loop = parse_alternative_ipv4("0x7f000001");
    assert_eq!(hex_loop, Some(Ipv4Addr::LOCALHOST));

    // Hex dotted 0x7f.0.0.1 -> 127.0.0.1
    let hex_dotted = parse_alternative_ipv4("0x7f.0.0.1");
    assert_eq!(hex_dotted, Some(Ipv4Addr::LOCALHOST));

    // Octal IP 017700000001 -> 127.0.0.1
    let oct_loop = parse_alternative_ipv4("017700000001");
    assert_eq!(oct_loop, Some(Ipv4Addr::LOCALHOST));

    // Octal dotted 0177.0.0.1 -> 127.0.0.1
    let oct_dotted = parse_alternative_ipv4("0177.0.0.1");
    assert_eq!(oct_dotted, Some(Ipv4Addr::LOCALHOST));

    // Shortened dotted 127.1 -> 127.0.0.1
    let short_loop = parse_alternative_ipv4("127.1");
    assert_eq!(short_loop, Some(Ipv4Addr::LOCALHOST));

    // Shortened dotted 10.1 -> 10.0.0.1
    let short_priv = parse_alternative_ipv4("10.1");
    assert_eq!(short_priv, Some(Ipv4Addr::new(10, 0, 0, 1)));

    // Zero 0 -> 0.0.0.0
    let zero_ip = parse_alternative_ipv4("0");
    assert_eq!(zero_ip, Some(Ipv4Addr::UNSPECIFIED));

    // Non-numeric strings return None
    assert_eq!(parse_alternative_ipv4("example.com"), None);
    assert_eq!(parse_alternative_ipv4("127.0.0.1.5"), None);
}

#[test]
fn test_parse_ip_or_numeric_host_helper() {
    assert_eq!(
        parse_ip_or_numeric_host("127.0.0.1"),
        Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
    );
    assert_eq!(
        parse_ip_or_numeric_host("[::1]"),
        Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
    );
    assert_eq!(
        parse_ip_or_numeric_host("2130706433"),
        Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
    );
    assert_eq!(parse_ip_or_numeric_host("github.com"), None);
}

#[test]
fn test_is_ssrf_blocked_ip_generic() {
    let v4_loop = IpAddr::V4(Ipv4Addr::LOCALHOST);
    assert!(is_ssrf_blocked_ip(&v4_loop));

    let v4_pub = IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34));
    assert!(!is_ssrf_blocked_ip(&v4_pub));

    let v6_loop = IpAddr::V6(Ipv6Addr::LOCALHOST);
    assert!(is_ssrf_blocked_ip(&v6_loop));

    assert!(!is_ssrf_blocked_ip_with_options(&v4_loop, true));
    assert!(!is_ssrf_blocked_ip_with_options(&v6_loop, true));

    // Even with allow_loopback=true, metadata is blocked
    let v4_meta = IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254));
    assert!(is_ssrf_blocked_ip_with_options(&v4_meta, true));
}

#[test]
fn test_host_allowlist_matching() {
    let all = HostAllowlist::all_public();
    assert!(all.is_allowed("example.com"));
    assert!(all.is_allowed("api.github.com"));

    let specific = HostAllowlist::new(vec![
        "example.com".to_owned(),
        "*.github.com".to_owned(),
        "crates.io".to_owned(),
    ]);

    assert!(specific.is_allowed("example.com"));
    assert!(specific.is_allowed("example.com."));
    assert!(specific.is_allowed("EXAMPLE.COM"));
    assert!(specific.is_allowed("github.com"));
    assert!(specific.is_allowed("api.github.com"));
    assert!(specific.is_allowed("raw.github.com"));
    assert!(specific.is_allowed("crates.io"));

    // Disallowed
    assert!(!specific.is_allowed("evil.com"));
    assert!(!specific.is_allowed("notgithub.com"));
    assert!(!specific.is_allowed("githubusercontent.com"));
}

#[test]
fn test_content_type_filtering() {
    // Permitted text formats
    assert!(is_allowed_content_type("text/plain"));
    assert!(is_allowed_content_type("text/html"));
    assert!(is_allowed_content_type("text/html; charset=utf-8"));
    assert!(is_allowed_content_type("text/css"));
    assert!(is_allowed_content_type("text/csv"));
    assert!(is_allowed_content_type("text/markdown"));
    assert!(is_allowed_content_type("text/javascript"));

    // Permitted JSON / XML / JS formats
    assert!(is_allowed_content_type("application/json"));
    assert!(is_allowed_content_type("application/json; charset=utf-8"));
    assert!(is_allowed_content_type("application/ld+json"));
    assert!(is_allowed_content_type("application/problem+json"));
    assert!(is_allowed_content_type("application/xml"));
    assert!(is_allowed_content_type("application/xhtml+xml"));
    assert!(is_allowed_content_type("application/atom+xml"));
    assert!(is_allowed_content_type("application/javascript"));
    assert!(is_allowed_content_type("application/x-javascript"));

    // Rejected binary / streaming types
    assert!(!is_allowed_content_type("image/png"));
    assert!(!is_allowed_content_type("image/jpeg"));
    assert!(!is_allowed_content_type("image/gif"));
    assert!(!is_allowed_content_type("application/octet-stream"));
    assert!(!is_allowed_content_type("application/pdf"));
    assert!(!is_allowed_content_type("application/zip"));
    assert!(!is_allowed_content_type("application/gzip"));
    assert!(!is_allowed_content_type("video/mp4"));
    assert!(!is_allowed_content_type("audio/mpeg"));
    assert!(!is_allowed_content_type(""));
}

#[test]
fn test_url_parsing_and_sanitation() {
    let parsed1 = ParsedUrl::parse("http://example.com/path?query=1");
    let Ok(u1) = parsed1 else {
        panic!("failed to parse standard http url");
    };
    assert_eq!(u1.scheme, "http");
    assert_eq!(u1.host, "example.com");
    assert_eq!(u1.port, 80);
    assert_eq!(u1.path_and_query, "/path?query=1");
    assert_eq!(u1.to_url_string(), "http://example.com/path?query=1");

    let parsed_ipv6 = ParsedUrl::parse("http://[::1]:9000/test");
    let Ok(u3) = parsed_ipv6 else {
        panic!("failed to parse ipv6 url");
    };
    assert_eq!(u3.scheme, "http");
    assert_eq!(u3.host, "::1");
    assert_eq!(u3.port, 9000);
    assert_eq!(u3.path_and_query, "/test");

    // HTTPS URL parsing with default and custom ports
    let parsed_https = ParsedUrl::parse("https://api.github.com/v1/repos");
    let Ok(u_https) = parsed_https else {
        panic!("failed to parse standard https url");
    };
    assert_eq!(u_https.scheme, "https");
    assert_eq!(u_https.host, "api.github.com");
    assert_eq!(u_https.port, 443);
    assert_eq!(u_https.path_and_query, "/v1/repos");
    assert_eq!(u_https.to_url_string(), "https://api.github.com/v1/repos");

    let parsed_https_port = ParsedUrl::parse("https://api.github.com:8443/");
    let Ok(u_https_port) = parsed_https_port else {
        panic!("failed to parse https url with custom port");
    };
    assert_eq!(u_https_port.scheme, "https");
    assert_eq!(u_https_port.host, "api.github.com");
    assert_eq!(u_https_port.port, 8443);
    assert_eq!(u_https_port.to_url_string(), "https://api.github.com:8443/");

    // Rejections
    assert!(ParsedUrl::parse("file://etc/passwd").is_err());
    assert!(ParsedUrl::parse("ftp://example.com").is_err());
    assert!(ParsedUrl::parse("http://user:pass@example.com").is_err());
    assert!(ParsedUrl::parse("http://").is_err());
    assert!(ParsedUrl::parse("not_a_url").is_err());
}

#[test]
fn test_resolve_redirect_url() {
    let base = ParsedUrl {
        scheme: "http".to_owned(),
        host: "example.com".to_owned(),
        port: 80,
        path_and_query: "/dir/index.html".to_owned(),
    };

    let abs_res = resolve_redirect_url(&base, "http://other.org/page");
    assert_eq!(abs_res.as_deref(), Ok("http://other.org/page"));

    let proto_rel = resolve_redirect_url(&base, "//other.org/api");
    assert_eq!(proto_rel.as_deref(), Ok("http://other.org/api"));

    let root_rel = resolve_redirect_url(&base, "/new_path");
    assert_eq!(root_rel.as_deref(), Ok("http://example.com/new_path"));

    let rel = resolve_redirect_url(&base, "subpage.html");
    assert_eq!(rel.as_deref(), Ok("http://example.com/dir/subpage.html"));
}

#[test]
fn test_http_fetch_tool_metadata() {
    let tool = HttpFetchTool::new();
    assert_eq!(tool.name().as_str(), "http_fetch");
    assert_eq!(tool.permission(), Permission::Network);
    assert_eq!(tool.timeout(), DEFAULT_HTTP_TIMEOUT);
    assert_eq!(DEFAULT_MAX_FETCH_BYTES, 1024 * 1024);
    assert_eq!(MAX_FETCH_BYTES_LIMIT, 4 * 1024 * 1024);
    assert_eq!(DEFAULT_MAX_REDIRECTS, 5);
    assert_eq!(DEFAULT_FALLBACK_CONTENT_TYPE, "text/plain");

    let spec = tool.spec();
    assert_eq!(spec.name.as_str(), "http_fetch");
    assert!(spec.parameters.get("properties").is_some());
    assert!(spec.parameters.get("required").is_some());
}

async fn assert_ssrf_denied_target(tool: &HttpFetchTool, target_url: &str) {
    let res = tool
        .execute(&json!({
            "url": target_url
        }))
        .await;

    assert!(
        res.is_err(),
        "expected SSRF block for '{target_url}', but request succeeded"
    );

    if let Err(ToolError::PermissionDenied { name, reason, .. }) = &res {
        assert_eq!(name.as_str(), "http_fetch");
        assert!(
            reason.contains("SSRF") || reason.contains("restricted") || reason.contains("blocked"),
            "unexpected denial reason for '{target_url}': {reason}"
        );
    } else if let Err(ToolError::InvalidArgs { name, .. }) = &res {
        assert_eq!(name.as_str(), "http_fetch");
    } else {
        assert!(
            matches!(
                res,
                Err(ToolError::PermissionDenied { .. } | ToolError::InvalidArgs { .. })
            ),
            "expected PermissionDenied or InvalidArgs for '{target_url}', got: {res:?}"
        );
    }
}

#[tokio::test]
async fn test_http_fetch_ssrf_hard_deny_matrix() {
    let tool = HttpFetchTool::new();

    let blocked_targets = [
        // 1. Loopback IPv4
        "http://127.0.0.1:8080/secret",
        "http://127.0.0.2:80/data",
        "http://127.255.255.254:9999/",
        // 2. Loopback Hostnames
        "http://localhost:8080/",
        "http://foo.localhost:3000/api",
        // 3. Loopback IPv6
        "http://[::1]:8080/",
        // 4. Cloud Metadata
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://instance-data/latest/meta-data/",
        "http://metadata/v1/",
        "http://100.100.100.200/latest/meta-data/",
        // 5. Private RFC 1918
        "http://10.0.0.1:8080/admin",
        "http://192.168.1.1/router",
        "http://172.16.0.1:8080/",
        // 6. Decimal & Hex IP Bypasses
        "http://2130706433:8080/",   // 127.0.0.1
        "http://2852039166:80/",     // 169.254.169.254
        "http://0x7f000001:8000/",   // 127.0.0.1
        "http://017700000001:8000/", // 127.0.0.1
        "http://127.1:8080/",        // 127.0.0.1
        "http://10.1:8080/",         // 10.0.0.1
        "http://0:8000/",            // 0.0.0.0
        "http://0.0.0.0:8000/",      // 0.0.0.0
        // 7. IPv4-mapped IPv6
        "http://[::ffff:127.0.0.1]:8080/",
        "http://[::ffff:7f00:1]:8080/",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:10.0.0.1]/",
        // 8. IPv6 ULA & Link-Local
        "http://[fc00::1]:8080/",
        "http://[fe80::1]:8080/",
    ];

    for target_url in blocked_targets {
        assert_ssrf_denied_target(&tool, target_url).await;
    }
}

#[tokio::test]
async fn test_http_fetch_allowlist_enforcement() {
    let allowlist = HostAllowlist::new(vec![
        "api.example.com".to_owned(),
        "*.trusted.org".to_owned(),
    ]);
    let tool = HttpFetchTool::with_allowlist(allowlist);

    // Forbidden host
    let res_forbidden = tool
        .execute(&json!({
            "url": "http://evil.com/data"
        }))
        .await;

    let Err(ToolError::PermissionDenied { reason, .. }) = res_forbidden else {
        panic!("expected PermissionDenied for unlisted host");
    };
    assert!(reason.contains("not in the allowed host list"));
}

#[tokio::test]
async fn test_http_fetch_arguments_validation() {
    let tool = HttpFetchTool::new();

    // Missing 'url' argument
    let err_missing = tool.execute(&json!({})).await;
    assert!(matches!(err_missing, Err(ToolError::InvalidArgs { .. })));

    // Unsupported scheme
    let err_scheme = tool
        .execute(&json!({
            "url": "file://etc/hosts"
        }))
        .await;
    assert!(matches!(err_scheme, Err(ToolError::InvalidArgs { .. })));

    // Userinfo in URL
    let err_auth = tool
        .execute(&json!({
            "url": "http://admin:secret@example.com/"
        }))
        .await;
    assert!(matches!(err_auth, Err(ToolError::InvalidArgs { .. })));
}

#[tokio::test]
async fn test_http_fetch_successful_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };

    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let read_res = socket.read(&mut buf).await;
        assert!(read_res.is_ok());
        let response = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 13\r\n\r\nHello, World!";
        let write_res = socket.write_all(response.as_bytes()).await;
        assert!(write_res.is_ok());
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!("http://127.0.0.1:{}/greeting", local_addr.port());

    let res = tool.execute(&json!({ "url": url })).await;
    let Ok(val) = res else {
        panic!("expected successful fetch, got error: {res:?}");
    };

    assert_eq!(val.get("status_code"), Some(&json!(200)));
    assert_eq!(val.get("status_text"), Some(&json!("OK")));
    assert_eq!(val.get("content"), Some(&json!("Hello, World!")));
    assert_eq!(val.get("bytes_read"), Some(&json!(13)));
    assert_eq!(val.get("truncated"), Some(&json!(false)));
    assert_eq!(val.get("redirect_count"), Some(&json!(0)));
}

#[tokio::test]
async fn test_http_fetch_chunked_transfer_encoding() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };

    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let read_res = socket.read(&mut buf).await;
        assert!(read_res.is_ok());
        let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n7\r\n{\"msg\":\r\n8\r\n\"chunk\"}\r\n0\r\n\r\n";
        let write_res = socket.write_all(response.as_bytes()).await;
        assert!(write_res.is_ok());
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!("http://127.0.0.1:{}/json_stream", local_addr.port());

    let res = tool.execute(&json!({ "url": url })).await;
    let Ok(val) = res else {
        panic!("expected successful chunked fetch, got: {res:?}");
    };

    assert_eq!(val.get("status_code"), Some(&json!(200)));
    assert_eq!(val.get("content"), Some(&json!("{\"msg\":\"chunk\"}")));
    assert_eq!(val.get("truncated"), Some(&json!(false)));
}

#[tokio::test]
async fn test_http_fetch_content_type_rejection() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };

    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let read_res = socket.read(&mut buf).await;
        assert!(read_res.is_ok());
        let response =
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 4\r\n\r\nPNG!";
        let write_res = socket.write_all(response).await;
        assert!(write_res.is_ok());
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!("http://127.0.0.1:{}/logo.png", local_addr.port());

    let res = tool.execute(&json!({ "url": url })).await;
    let Err(ToolError::ExecutionFailed { message, .. }) = res else {
        panic!("expected ExecutionFailed for image/png content-type, got: {res:?}");
    };
    assert!(message.contains("unsupported Content-Type 'image/png'"));
}

#[tokio::test]
async fn test_http_fetch_size_cap_truncation() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };

    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let read_res = socket.read(&mut buf).await;
        assert!(read_res.is_ok());
        let body = "A".repeat(100);
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 100\r\n\r\n{body}"
        );
        let write_res = socket.write_all(response.as_bytes()).await;
        assert!(write_res.is_ok());
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!("http://127.0.0.1:{}/long", local_addr.port());

    let res = tool
        .execute(&json!({
            "url": url,
            "max_bytes": 20
        }))
        .await;

    let Ok(val) = res else {
        panic!("expected successful truncated fetch, got: {res:?}");
    };

    assert_eq!(val.get("status_code"), Some(&json!(200)));
    assert_eq!(val.get("bytes_read"), Some(&json!(20)));
    assert_eq!(val.get("truncated"), Some(&json!(true)));
    assert_eq!(val.get("content"), Some(&json!("A".repeat(20))));
}

#[tokio::test]
async fn test_http_fetch_redirect_loop_and_max_redirects() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };
    let port = local_addr.port();

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let read_res = socket.read(&mut buf).await;
            assert!(read_res.is_ok());
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port}/loop\r\nContent-Length: 0\r\n\r\n"
            );
            let write_res = socket.write_all(response.as_bytes()).await;
            assert!(write_res.is_ok());
        }
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!("http://127.0.0.1:{port}/loop");

    let res = tool.execute(&json!({ "url": url })).await;
    let Err(ToolError::TooLarge { detail, .. }) = res else {
        panic!("expected TooLarge for redirect loop, got: {res:?}");
    };
    assert!(detail.contains("exceeded maximum redirects limit"));
}

#[tokio::test]
async fn test_http_fetch_redirect_to_ssrf_blocked_metadata() {
    let listener = TcpListener::bind("127.0.0.1:0").await;
    let Ok(listener) = listener else {
        panic!("failed to bind mock TCP listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to get local addr");
    };

    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let read_res = socket.read(&mut buf).await;
        assert!(read_res.is_ok());
        // Redirect to cloud metadata endpoint
        let response = "HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/latest/meta-data/\r\nContent-Length: 0\r\n\r\n";
        let write_res = socket.write_all(response.as_bytes()).await;
        assert!(write_res.is_ok());
    });

    let tool = HttpFetchTool::new().with_allow_loopback(true);
    let url = format!(
        "http://127.0.0.1:{}/redirect_to_metadata",
        local_addr.port()
    );

    let res = tool.execute(&json!({ "url": url })).await;
    let Err(ToolError::PermissionDenied { reason, .. }) = res else {
        panic!("expected PermissionDenied on redirect to metadata, got: {res:?}");
    };
    assert!(reason.contains("SSRF") || reason.contains("restricted IP address"));
}

#[tokio::test]
async fn test_http_fetch_registry_registration_and_policy() {
    let registry = ToolRegistry::with_builtins(Policy::default_desktop());
    let tool_opt = registry.get(&ToolName::new("http_fetch"));
    assert!(tool_opt.is_some(), "http_fetch tool must be in registry");

    let Ok(tool) = tool_opt.ok_or("missing tool") else {
        panic!("missing tool");
    };
    assert_eq!(tool.permission(), Permission::Network);
    assert_eq!(tool.name().as_str(), "http_fetch");
}

#[tokio::test]
async fn test_http_fetch_https_support() {
    let tool = HttpFetchTool::new();
    let res = tool
        .execute(&json!({
            "url": "https://example.com/api"
        }))
        .await;

    // Must NOT fail with "HTTPS transport is not supported"
    match res {
        Ok(val) => {
            let Some(status) = val.get("status_code").and_then(serde_json::Value::as_u64) else {
                panic!("status_code missing from response: {val:?}");
            };
            assert!(
                status == 200 || status == 404,
                "expected 200 or 404 from example.com, got {status}"
            );
            assert_eq!(
                val.get("url").and_then(serde_json::Value::as_str),
                Some("https://example.com/api")
            );
        }
        Err(ToolError::ExecutionFailed { message, .. }) => {
            assert!(
                !message.contains("HTTPS transport is not supported"),
                "unexpected reason: {message}"
            );
        }
        Err(e) => {
            panic!("unexpected error for HTTPS fetch: {e:?}");
        }
    }
}

#[test]
fn test_parse_raw_headers_version_validation() {
    let (code, text, headers) =
        parse_raw_headers("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n")
            .expect("valid HTTP/1.1 headers failed to parse");
    assert_eq!(code, 200);
    assert_eq!(text, "OK");
    assert_eq!(
        headers.get("content-type").map(String::as_str),
        Some("text/plain")
    );

    let (code, text, _) = parse_raw_headers("HTTP/1.0 404 Not Found\r\n\r\n")
        .expect("valid HTTP/1.0 headers failed to parse");
    assert_eq!(code, 404);
    assert_eq!(text, "Not Found");

    let err = parse_raw_headers("FTP/1.0 200 OK\r\n\r\n");
    assert!(err.is_err());
    if let Err(ToolError::ExecutionFailed { message, .. }) = err {
        assert!(message.contains("invalid or unsupported HTTP version"));
    }
}
