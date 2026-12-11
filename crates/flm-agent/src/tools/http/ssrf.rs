#![forbid(unsafe_code)]
//! SSRF (Server-Side Request Forgery) protection and IP address verification.
//!
//! Re-exports the Single Source of Truth from [`flm_config::ssrf`] (`SEC-14`).

use std::net::IpAddr;

pub use flm_config::ssrf::{
    ALIBABA_METADATA_IPV4, CLOUD_METADATA_IPV4, HOST_INSTANCE_DATA, HOST_LOCALHOST, HOST_METADATA,
    HOST_METADATA_GOOGLE, HOST_METADATA_TENCENT, is_rfc1918_ipv4, is_ssrf_blocked_hostname,
    is_ssrf_blocked_ip_ext, is_ssrf_blocked_ip_with_options, is_ssrf_blocked_ipv4,
    is_ssrf_blocked_ipv6, parse_alternative_ipv4, parse_ip_or_numeric_host,
};

/// Returns `true` if `ip` is blocked under strict SSRF policy (loopback, LAN, CGNAT, link-local, and metadata all denied).
#[must_use]
pub const fn is_ssrf_blocked_ip(ip: &IpAddr) -> bool {
    flm_config::ssrf::is_ssrf_blocked_ip_strict(ip)
}
