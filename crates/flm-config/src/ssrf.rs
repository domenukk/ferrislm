#![forbid(unsafe_code)]
//! Single Source of Truth for SSRF (Server-Side Request Forgery) IP, hostname, and numeric host checks.

use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    str::FromStr,
};

/// Cloud metadata IPv4 address (`169.254.169.254`).
pub const CLOUD_METADATA_IPV4: &str = "169.254.169.254";
/// Alibaba Cloud metadata IPv4 address (`100.100.100.200`).
pub const ALIBABA_METADATA_IPV4: &str = "100.100.100.200";
/// Google Cloud metadata hostname.
pub const HOST_METADATA_GOOGLE: &str = "metadata.google.internal";
/// Generic cloud metadata hostname.
pub const HOST_METADATA: &str = "metadata";
/// AWS EC2 metadata hostname.
pub const HOST_INSTANCE_DATA: &str = "instance-data";
/// Localhost hostname.
pub const HOST_LOCALHOST: &str = "localhost";
/// Tencent Cloud metadata hostname.
pub const HOST_METADATA_TENCENT: &str = "metadata.tencentyun.com";

const IPV4_THIS_NET_B0: u8 = 0;
const IPV4_RFC1918_10_B0: u8 = 10;
const IPV4_CGNAT_B0: u8 = 100;
const IPV4_CGNAT_B1_MIN: u8 = 64;
const IPV4_CGNAT_B1_MAX: u8 = 127;
const IPV4_LOOPBACK_B0: u8 = 127;
const IPV4_LINK_LOCAL_B0: u8 = 169;
const IPV4_LINK_LOCAL_B1: u8 = 254;
const IPV4_RFC1918_172_B0: u8 = 172;
const IPV4_RFC1918_172_B1_MIN: u8 = 16;
const IPV4_RFC1918_172_B1_MAX: u8 = 31;
const IPV4_192_B0: u8 = 192;
const IPV4_IETF_AND_DOC_B1: u8 = 0;
const IPV4_IETF_PROTOCOL_B2: u8 = 0;
const IPV4_TEST_NET_1_B2: u8 = 2;
const IPV4_6TO4_RELAY_B1: u8 = 88;
const IPV4_6TO4_RELAY_B2: u8 = 99;
const IPV4_RFC1918_192_B1: u8 = 168;
const IPV4_198_B0: u8 = 198;
const IPV4_BENCHMARK_B1_A: u8 = 18;
const IPV4_BENCHMARK_B1_B: u8 = 19;
const IPV4_TEST_NET_2_B1: u8 = 51;
const IPV4_TEST_NET_2_B2: u8 = 100;
const IPV4_TEST_NET_3_B0: u8 = 203;
const IPV4_TEST_NET_3_B1: u8 = 0;
const IPV4_TEST_NET_3_B2: u8 = 113;
const IPV4_MULTICAST_MIN_B0: u8 = 224;

const IPV6_MAPPED_MARKER: u16 = 0xffff;
const IPV6_NAT64_S0: u16 = 0x0064;
const IPV6_NAT64_S1: u16 = 0xff9b;
const IPV6_NAT64_LOCAL_S2: u16 = 0x0001;
const IPV6_DISCARD_S0: u16 = 0x0100;
const IPV6_DUMMY_PREFIX_S3: u16 = 0x0001;
const IPV6_IETF_S0: u16 = 0x2001;
const IPV6_TEREDO_S1: u16 = 0x0000;
const IPV6_BENCHMARK_S1: u16 = 0x0002;
const IPV6_ORCHID_MASK: u16 = 0xfff0;
const IPV6_ORCHID_V1_S1: u16 = 0x0010;
const IPV6_ORCHID_V2_S1: u16 = 0x0020;
const IPV6_IETF_PROTOCOL_END_S1: u16 = 0x0200;
const IPV6_DOC_3849_S1: u16 = 0x0db8;
const IPV6_6TO4_S0: u16 = 0x2002;
const IPV6_DOC_9637_S0: u16 = 0x3fff;
const IPV6_DOC_9637_S1_MASK: u16 = 0xf000;
const IPV6_SRV6_S0: u16 = 0x5f00;
const IPV6_ISATAP_S4_MASK: u16 = 0xfdff;
const IPV6_ISATAP_S5: u16 = 0x5efe;
const IPV6_ULA_MASK: u16 = 0xfe00;
const IPV6_ULA_PREFIX: u16 = 0xfc00;
const IPV6_SCOPED_UNICAST_MASK: u16 = 0xffc0;
const IPV6_LINK_LOCAL_PREFIX: u16 = 0xfe80;
const IPV6_SITE_LOCAL_PREFIX: u16 = 0xfec0;
const IPV6_MULTICAST_MASK: u16 = 0xff00;
const IPV6_MULTICAST_PREFIX: u16 = 0xff00;
const IPV6_AWS_IMDS_S0: u16 = 0xfd00;
const IPV6_AWS_IMDS_S1: u16 = 0x0ec2;
const IPV6_AWS_IMDS_S7: u16 = 0x0254;

/// Checks if an IPv4 octet quartet belongs to RFC 1918 private address ranges (`10/8`, `172.16/12`, `192.168/16`).
#[must_use]
pub const fn is_rfc1918_ipv4(octets: [u8; 4]) -> bool {
    octets[0] == IPV4_RFC1918_10_B0
        || (octets[0] == IPV4_RFC1918_172_B0
            && octets[1] >= IPV4_RFC1918_172_B1_MIN
            && octets[1] <= IPV4_RFC1918_172_B1_MAX)
        || (octets[0] == IPV4_192_B0 && octets[1] == IPV4_RFC1918_192_B1)
}

const fn is_private_or_loopback_ipv4(octets: [u8; 4]) -> bool {
    octets[0] == IPV4_LOOPBACK_B0 || octets[0] == IPV4_THIS_NET_B0 || is_rfc1918_ipv4(octets)
}

const fn is_reserved_or_special_ipv4(ip: Ipv4Addr, octets: [u8; 4]) -> bool {
    // Link-Local / AWS/GCP Metadata: 169.254.0.0/16
    if octets[0] == IPV4_LINK_LOCAL_B0 && octets[1] == IPV4_LINK_LOCAL_B1 {
        return true;
    }
    // CGNAT / Shared Address Space: 100.64.0.0/10 (includes Alibaba metadata 100.100.100.200)
    if octets[0] == IPV4_CGNAT_B0
        && octets[1] >= IPV4_CGNAT_B1_MIN
        && octets[1] <= IPV4_CGNAT_B1_MAX
    {
        return true;
    }
    // RFC 6890 IETF Protocol Assignments: 192.0.0.0/24 & RFC 5737 TEST-NET-1: 192.0.2.0/24
    if octets[0] == IPV4_192_B0
        && octets[1] == IPV4_IETF_AND_DOC_B1
        && (octets[2] == IPV4_IETF_PROTOCOL_B2 || octets[2] == IPV4_TEST_NET_1_B2)
    {
        return true;
    }
    // Deprecated 6to4 Relay Anycast (RFC 3068 / RFC 7526): 192.88.99.0/24
    if octets[0] == IPV4_192_B0
        && octets[1] == IPV4_6TO4_RELAY_B1
        && octets[2] == IPV4_6TO4_RELAY_B2
    {
        return true;
    }
    // Benchmarking (RFC 2544): 198.18.0.0/15
    if octets[0] == IPV4_198_B0
        && (octets[1] == IPV4_BENCHMARK_B1_A || octets[1] == IPV4_BENCHMARK_B1_B)
    {
        return true;
    }
    // RFC 5737 TEST-NET-2: 198.51.100.0/24
    if octets[0] == IPV4_198_B0
        && octets[1] == IPV4_TEST_NET_2_B1
        && octets[2] == IPV4_TEST_NET_2_B2
    {
        return true;
    }
    // RFC 5737 TEST-NET-3: 203.0.113.0/24
    if octets[0] == IPV4_TEST_NET_3_B0
        && octets[1] == IPV4_TEST_NET_3_B1
        && octets[2] == IPV4_TEST_NET_3_B2
    {
        return true;
    }
    // Multicast (224.0.0.0/4), Class E Reserved (240.0.0.0/4), and Limited Broadcast (255.255.255.255)
    octets[0] >= IPV4_MULTICAST_MIN_B0 || ip.is_broadcast()
}

/// Checks if an IPv4 address belongs to any non-global, private, loopback, link-local, CGNAT,
/// 6to4-relay, benchmarking, documentation, multicast, reserved, or broadcast range (`SEC-17`, `L179.B`).
#[must_use]
pub const fn is_ssrf_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    is_private_or_loopback_ipv4(octets) || is_reserved_or_special_ipv4(ip, octets)
}

/// Returns `true` for IPv4-mapped IPv6 addresses (`::ffff:0:0/96`).
const fn is_ipv4_mapped_ipv6(segments: [u16; 8]) -> bool {
    segments[0] == 0
        && segments[1] == 0
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0
        && segments[5] == IPV6_MAPPED_MARKER
}

const fn extract_ipv4_mapped(segments: [u16; 8]) -> Option<Ipv4Addr> {
    if is_ipv4_mapped_ipv6(segments) {
        let [b0, b1] = segments[6].to_be_bytes();
        let [b2, b3] = segments[7].to_be_bytes();
        Some(Ipv4Addr::new(b0, b1, b2, b3))
    } else {
        None
    }
}

const fn is_aws_imds_ipv6(segments: [u16; 8]) -> bool {
    segments[0] == IPV6_AWS_IMDS_S0
        && segments[1] == IPV6_AWS_IMDS_S1
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0
        && segments[5] == 0
        && segments[6] == 0
        && segments[7] == IPV6_AWS_IMDS_S7
}

const fn is_ula_ipv6(segments: [u16; 8]) -> bool {
    (segments[0] & IPV6_ULA_MASK) == IPV6_ULA_PREFIX
}

const fn is_isatap_ipv6(segments: [u16; 8]) -> bool {
    segments[5] == IPV6_ISATAP_S5 && (segments[4] & IPV6_ISATAP_S4_MASK) == 0
}

const fn is_transition_prefix_ipv6(segments: [u16; 8]) -> bool {
    // Unspecified (::/128), loopback (::1/128), and deprecated IPv4-compatible (::/96)
    let is_v4_compat_or_local = segments[0] == 0
        && segments[1] == 0
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0
        && segments[5] == 0;
    // RFC 2765 SIIT IPv4-translated prefix: ::ffff:0:0:0/96
    let is_siit = segments[0] == 0
        && segments[1] == 0
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == IPV6_MAPPED_MARKER
        && segments[5] == 0;
    // RFC 6052 Well-Known NAT64 (64:ff9b::/96) and RFC 8215 Local-Use NAT64 (64:ff9b:1::/48,
    // covering /48, /56, /64, /72, and /96 IPv4 encodings unconditionally)
    let is_nat64 = segments[0] == IPV6_NAT64_S0
        && segments[1] == IPV6_NAT64_S1
        && ((segments[2] == 0 && segments[3] == 0 && segments[4] == 0 && segments[5] == 0)
            || segments[2] == IPV6_NAT64_LOCAL_S2);
    // RFC 4380 Teredo (2001:0000::/32), RFC 3056 6to4 (2002::/16), and RFC 5214 ISATAP
    let is_teredo = segments[0] == IPV6_IETF_S0 && segments[1] == IPV6_TEREDO_S1;
    let is_6to4 = segments[0] == IPV6_6TO4_S0;

    is_v4_compat_or_local || is_siit || is_nat64 || is_teredo || is_6to4 || is_isatap_ipv6(segments)
}

const fn is_special_purpose_ipv6(segments: [u16; 8]) -> bool {
    if is_aws_imds_ipv6(segments) || is_ula_ipv6(segments) {
        return true;
    }
    // Link-Local (fe80::/10) and deprecated Site-Local (fec0::/10)
    let scoped = segments[0] & IPV6_SCOPED_UNICAST_MASK;
    if scoped == IPV6_LINK_LOCAL_PREFIX || scoped == IPV6_SITE_LOCAL_PREFIX {
        return true;
    }
    // Multicast (ff00::/8)
    if (segments[0] & IPV6_MULTICAST_MASK) == IPV6_MULTICAST_PREFIX {
        return true;
    }
    // RFC 6666 Discard-Only (100::/64) and RFC 9780 Dummy Prefix (100:0:0:1::/64)
    if segments[0] == IPV6_DISCARD_S0
        && segments[1] == 0
        && segments[2] == 0
        && (segments[3] == 0 || segments[3] == IPV6_DUMMY_PREFIX_S3)
    {
        return true;
    }
    // IETF Protocol Assignments (2001::/23), including Teredo (2001:0000::/32),
    // Benchmarking (2001:2::/48), ORCHID (2001:10::/28), ORCHIDv2 (2001:20::/28),
    // plus RFC 3849 Documentation (2001:db8::/32)
    if segments[0] == IPV6_IETF_S0 {
        let orchid_band = segments[1] & IPV6_ORCHID_MASK;
        let is_benchmark = segments[1] == IPV6_BENCHMARK_S1 && segments[2] == 0;
        let is_orchid = orchid_band == IPV6_ORCHID_V1_S1 || orchid_band == IPV6_ORCHID_V2_S1;
        if is_benchmark
            || is_orchid
            || segments[1] < IPV6_IETF_PROTOCOL_END_S1
            || segments[1] == IPV6_DOC_3849_S1
        {
            return true;
        }
    }
    // RFC 9637 Documentation prefix: 3fff::/20
    if segments[0] == IPV6_DOC_9637_S0 && (segments[1] & IPV6_DOC_9637_S1_MASK) == 0 {
        return true;
    }
    // RFC 9602 SRv6 SIDs: 5f00::/16
    segments[0] == IPV6_SRV6_S0
}

/// Checks if an IPv6 address belongs to a reserved, local, transition, or SSRF-blocked range.
///
/// Covers loopback, unspecified, ULA, link-local, site-local, multicast, AWS IMDS, NAT64, SIIT,
/// Teredo, 6to4, ISATAP, discard, benchmarking, ORCHID, `ORCHIDv2`, documentation, `SRv6`, and
/// non-global IPv4-mapped addresses.
#[must_use]
pub const fn is_ssrf_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() {
        return true;
    }
    let segments = ip.segments();
    if let Some(mapped_v4) = extract_ipv4_mapped(segments) {
        return is_ssrf_blocked_ipv4(mapped_v4);
    }
    is_transition_prefix_ipv6(segments) || is_special_purpose_ipv6(segments)
}

/// Strictly rejects every non-global and IPv4-transition IPv6 address (`SEC-17`, `L179.B`).
///
/// Unconditionally blocks `::/128`, `::1/128`, `::/96`, `::ffff:0:0/96` IPv4-mapped (including
/// public IPv4 targets), `::ffff:0:0:0/96` SIIT, `64:ff9b::/96` NAT64, `64:ff9b:1::/48` local-use
/// NAT64, `100::/64` discard, `2001:0000::/32` Teredo, `2001:2::/48` benchmarking, `2001:10::/28`
/// ORCHID, `2001:20::/28` `ORCHIDv2`, `2001:db8::/32` & `3fff::/20` documentation, `2002::/16`
/// 6to4, `5f00::/16` `SRv6`, ISATAP, `fc00::/7` ULA, `fe80::/10` link-local, and `ff00::/8`.
#[must_use]
pub const fn is_non_global_ipv6(ip: Ipv6Addr) -> bool {
    let segments = ip.segments();
    ip.is_loopback()
        || ip.is_unspecified()
        || is_ipv4_mapped_ipv6(segments)
        || is_transition_prefix_ipv6(segments)
        || is_special_purpose_ipv6(segments)
}

/// Canonical SSOT predicate rejecting every non-global IPv4 and non-global/transition IPv6 address
/// (`SEC-17`, `L179.B`).
#[must_use]
pub const fn is_non_global_ip(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_ssrf_blocked_ipv4(*v4),
        IpAddr::V6(v6) => is_non_global_ipv6(*v6),
    }
}

/// Checks if an IP address is blocked under SSRF security policy, with explicit flags for loopback and RFC 1918 / ULA LAN.
///
/// Cloud metadata (`169.254.169.254`, `100.100.100.200`, `fd00:ec2::254`), link-local, CGNAT,
/// NAT64, Teredo, 6to4, SIIT, ISATAP, and IPv4-mapped loopback/metadata forms remain blocked even
/// when `allow_lan` is `true`.
#[must_use]
pub const fn is_ssrf_blocked_ip_ext(ip: &IpAddr, allow_loopback: bool, allow_lan: bool) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let octets = v4.octets();
            if allow_loopback && octets[0] == IPV4_LOOPBACK_B0 {
                return false;
            }
            if allow_lan && is_rfc1918_ipv4(octets) {
                return false;
            }
            is_ssrf_blocked_ipv4(*v4)
        }
        IpAddr::V6(v6) => {
            if allow_loopback && v6.is_loopback() {
                return false;
            }
            let segments = v6.segments();
            if is_aws_imds_ipv6(segments) || is_isatap_ipv6(segments) {
                return true;
            }
            if let Some(mapped_v4) = extract_ipv4_mapped(segments) {
                let v4_ip = IpAddr::V4(mapped_v4);
                return is_ssrf_blocked_ip_ext(&v4_ip, false, allow_lan);
            }
            if allow_lan && is_ula_ipv6(segments) {
                return false;
            }
            is_ssrf_blocked_ipv6(*v6)
        }
    }
}

/// Checks if an IP address is blocked under SSRF security policy, optionally allowing loopback.
#[must_use]
pub const fn is_ssrf_blocked_ip_with_options(ip: &IpAddr, allow_loopback: bool) -> bool {
    is_ssrf_blocked_ip_ext(ip, allow_loopback, false)
}

/// Checks if an IP address is blocked by SSRF rules when `allow_lan` controls private RFC 1918 / ULA access.
#[must_use]
pub const fn is_ssrf_blocked_ip(ip: &IpAddr, allow_lan: bool) -> bool {
    is_ssrf_blocked_ip_ext(ip, false, allow_lan)
}

/// Checks if an IP address is blocked under strict SSRF policy (loopback, LAN, CGNAT, link-local, and metadata all denied).
#[must_use]
pub const fn is_ssrf_blocked_ip_strict(ip: &IpAddr) -> bool {
    is_ssrf_blocked_ip_ext(ip, false, false)
}

/// Checks if a hostname matches cloud metadata endpoints (`metadata.google.internal`, `metadata`,
/// `instance-data`, `metadata.tencentyun.com`, `169.254.169.254`, `100.100.100.200`).
#[must_use]
pub fn is_ssrf_metadata_hostname(host: &str) -> bool {
    let lower = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    lower == HOST_METADATA_GOOGLE
        || lower.ends_with(&format!(".{HOST_METADATA_GOOGLE}"))
        || lower == HOST_METADATA
        || lower == HOST_INSTANCE_DATA
        || lower.ends_with(&format!(".{HOST_INSTANCE_DATA}"))
        || lower == HOST_METADATA_TENCENT
        || lower == CLOUD_METADATA_IPV4
        || lower == ALIBABA_METADATA_IPV4
}

/// Checks if a hostname matches cloud metadata, loopback, mDNS `.local`, `.internal`, or numeric SSRF hosts.
#[must_use]
pub fn is_ssrf_blocked_hostname(host: &str) -> bool {
    let lower = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if lower.is_empty() || is_ssrf_metadata_hostname(&lower) {
        return true;
    }

    let tld = lower.split('.').next_back();
    if lower == HOST_LOCALHOST
        || lower.ends_with(&format!(".{HOST_LOCALHOST}"))
        || tld == Some("local")
        || tld == Some("internal")
    {
        return true;
    }

    if let Some(ip) = parse_ip_or_numeric_host(&lower) {
        return is_non_global_ip(&ip);
    }

    false
}

fn parse_numeric_component(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(hex_str) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex_str.is_empty() {
            return None;
        }
        match u64::from_str_radix(hex_str, 16) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(error = %err, hex_str, "Failed parsing hex IP component");
                None
            }
        }
    } else if trimmed.len() > 1 && trimmed.starts_with('0') {
        if !trimmed.chars().all(|c| ('0'..='7').contains(&c)) {
            return None;
        }
        match u64::from_str_radix(trimmed, 8) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(error = %err, trimmed, "Failed parsing octal IP component");
                None
            }
        }
    } else {
        if !trimmed.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        match trimmed.parse::<u64>() {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(error = %err, trimmed, "Failed parsing decimal IP component");
                None
            }
        }
    }
}

fn u64_to_u32_checked(val: u64, max: u64) -> Option<u32> {
    if val > max {
        return None;
    }
    match u32::try_from(val) {
        Ok(u) => Some(u),
        Err(err) => {
            tracing::trace!(error = %err, val, "Numeric component exceeded u32");
            None
        }
    }
}

fn combine_ipv4_components(numbers: &[u64]) -> Option<u32> {
    match numbers {
        [val] => u64_to_u32_checked(*val, 0xffff_ffff),
        [p0, p1] => {
            let u0 = u64_to_u32_checked(*p0, 0xff)?;
            let u1 = u64_to_u32_checked(*p1, 0x00ff_ffff)?;
            Some((u0 << 24) | u1)
        }
        [p0, p1, p2] => {
            let u0 = u64_to_u32_checked(*p0, 0xff)?;
            let u1 = u64_to_u32_checked(*p1, 0xff)?;
            let u2 = u64_to_u32_checked(*p2, 0xffff)?;
            Some((u0 << 24) | (u1 << 16) | u2)
        }
        [p0, p1, p2, p3] => {
            let u0 = u64_to_u32_checked(*p0, 0xff)?;
            let u1 = u64_to_u32_checked(*p1, 0xff)?;
            let u2 = u64_to_u32_checked(*p2, 0xff)?;
            let u3 = u64_to_u32_checked(*p3, 0xff)?;
            Some((u0 << 24) | (u1 << 16) | (u2 << 8) | u3)
        }
        _ => None,
    }
}

/// Parses alternative numeric IPv4 representations (decimal dword, hex, octal, shortened dotted).
#[must_use]
pub fn parse_alternative_ipv4(s: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }

    let mut numbers = Vec::with_capacity(parts.len());
    for part in parts {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return None;
        }
        numbers.push(parse_numeric_component(trimmed)?);
    }

    let u32_ip = combine_ipv4_components(&numbers)?;
    Some(Ipv4Addr::from(u32_ip))
}

/// Parses a standard IP literal or alternative numeric IPv4 host string.
#[must_use]
pub fn parse_ip_or_numeric_host(host: &str) -> Option<IpAddr> {
    let clean = host.trim().trim_matches('[').trim_matches(']');
    match IpAddr::from_str(clean) {
        Ok(ip) => return Some(ip),
        Err(parse_err) => {
            tracing::trace!(
                error = %parse_err,
                clean,
                "Standard IP parse failed, trying alternative IPv4 numeric formats"
            );
        }
    }
    parse_alternative_ipv4(clean).map(IpAddr::V4)
}

/// Extracts the canonical lowercase authority host (bracketed `[ipv6]` for IPv6 literals, single
/// trailing FQDN dot stripped for DNS names) from an `http://` or `https://` endpoint URL.
///
/// Rejects schemes other than `http`/`https`, embedded `@` userinfo credentials, whitespace,
/// backslashes, control characters, invalid `:port` numbers, and empty hosts (`[P0-2]`).
#[must_use]
pub fn extract_canonical_http_endpoint_host(url: &str) -> Option<String> {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'\\')
    {
        return None;
    }
    let (scheme, rest) = trimmed.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6_str, port_tail) = after_open.split_once(']')?;
        if !port_tail.is_empty() {
            let port_str = port_tail.strip_prefix(':')?;
            let Ok(port) = port_str.parse::<u16>() else {
                return None;
            };
            if port == 0 {
                return None;
            }
        }
        let Ok(parsed_v6) = Ipv6Addr::from_str(ipv6_str) else {
            return None;
        };
        return Some(format!("[{parsed_v6}]"));
    }
    let host_raw = if let Some((h, port_str)) = authority.split_once(':') {
        if port_str.contains(':') {
            return None;
        }
        let Ok(port) = port_str.parse::<u16>() else {
            return None;
        };
        if port == 0 {
            return None;
        }
        h
    } else {
        authority
    };
    let clean_host = host_raw.strip_suffix('.').unwrap_or(host_raw);
    if clean_host.is_empty() || clean_host.ends_with('.') || clean_host.starts_with('.') {
        return None;
    }
    Some(clean_host.to_ascii_lowercase())
}

/// Returns `true` when `canonical_host` refers strictly to a loopback host (`localhost`, `127.0.0.0/8`, `[::1]`).
#[must_use]
pub fn is_loopback_http_endpoint_host(canonical_host: &str) -> bool {
    let trimmed = canonical_host.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.eq_ignore_ascii_case(HOST_LOCALHOST) {
        return true;
    }
    parse_ip_or_numeric_host(unbracketed).is_some_and(|ip| ip.is_loopback())
}
