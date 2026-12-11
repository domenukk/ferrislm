#![forbid(unsafe_code)]
//! Embedded server URL advertisement, connection snippets, MCP loopback auth, and listener pumps (`L106.I`, `L168.A.3`, `L181.A`).

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use axum::{
    Json, Router,
    extract::Request,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use flm_chat::ChatError;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles, PlacementConfig};
use tokio::sync::watch;

use super::mobile_policy::{
    MobileAdmissionDecision, MobileDeviceTelemetryDto, THERMAL_STATUS_SEVERE,
    mobile_admission_and_header_middleware,
    update_embedded_server_mobile_telemetry as apply_mobile_guardrail_telemetry,
};
use crate::{
    DevicePowerTelemetryDto, NamedApiKey, ServeConfig, Server, TransportSource,
    UnixSocketAuthPolicy,
    config::{SharedDevicePowerTelemetry, new_device_power_handle},
};

/// Default embedded server maximum concurrent sessions (`4`).
pub const DEFAULT_EMBEDDED_MAX_CONCURRENT: usize = 4;
/// Default embedded server request queue depth (`16`).
pub const DEFAULT_EMBEDDED_MAX_QUEUE: usize = 16;
/// Refusal message when starting embedded server with zero named API keys (`L84.A.8`).
pub const ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY: &str =
    "Embedded server requires at least one named API key for authentication";

/// Highest network priority (`0`): wired USB-C / RJ45 Ethernet (`eth*`, `enx*`, `eno*`, `enp*`, `ens*`).
pub const IFACE_PRIORITY_ETHERNET: u8 = 0;
/// Second network priority (`1`): wired USB tethering / LAN (`usb*`, `rndis*`, `ncm*`).
pub const IFACE_PRIORITY_USB_LAN: u8 = 1;
/// Third network priority (`2`): Wi-Fi / Apple `en*` / hotspot (`wlan*`, `wlp*`, `wl*`, `en*`, `ap*`).
pub const IFACE_PRIORITY_WIFI: u8 = 2;
/// Fourth network priority (`3`): other non-loopback LAN or overlay interfaces (`tailscale*`, `wg*`, `bridge*`).
pub const IFACE_PRIORITY_OTHER: u8 = 3;
/// Fifth network priority (`4`): cellular, VPN tunnel, and container bridge interfaces (`rmnet*`, `pdp_ip*`, `tun*`).
pub const IFACE_PRIORITY_CELLULAR_OR_TUNNEL: u8 = 4;
/// Sentinel priority (`255`): skipped loopback/empty interface names (`lo`, `lo0`).
pub const IFACE_PRIORITY_SKIP: u8 = u8::MAX;

/// Canonical transport wire string for wired Ethernet.
pub const TRANSPORT_KIND_ETHERNET: &str = "ethernet";
/// Canonical transport wire string for wired USB LAN.
pub const TRANSPORT_KIND_USB: &str = "usb";
/// Canonical transport wire string for Wi-Fi.
pub const TRANSPORT_KIND_WIFI: &str = "wifi";

const ETHERNET_PREFIXES: &[&str] = &["eth", "enx", "eno", "enp", "ens"];
const USB_LAN_PREFIXES: &[&str] = &["usb", "rndis", "ncm"];
const WIFI_PREFIXES: &[&str] = &["wlan", "wlp", "wl", "en", "ap"];
const TUNNEL_PREFIXES: &[&str] = &["tun", "utun"];
const MESH_VPN_PREFIXES: &[&str] = &["tailscale", "wg"];
const EXCLUDED_CELLULAR_OR_VIRTUAL_PREFIXES: &[&str] = &[
    "rmnet", "ccmni", "pdp_ip", "docker", "veth", "virbr", "br-", "dummy",
];

const BEARER_PREFIX: &str = "Bearer";
const HEADER_X_API_KEY: &str = "x-api-key";
const HEADER_X_MCP_TOKEN: &str = "x-mcp-token";
const PATH_MCP_PREFIX: &str = "/mcp";

const RTF_UP: u32 = 0x0001;
const RTF_REJECT: u32 = 0x0200;
const FIB_TRIE_LOCAL_HOST_MARKER: &str = "/32 host LOCAL";
const FIB_TRIE_LEAF_PREFIX: &str = "|-- ";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_NET_FIB_TRIE_PATH: &str = "/proc/net/fib_trie";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_NET_ROUTE_PATH: &str = "/proc/net/route";
#[cfg(any(target_os = "linux", target_os = "android"))]
const SYS_CLASS_NET_DIR: &str = "/sys/class/net";

static EMBEDDED_DEVICE_POWER: OnceLock<SharedDevicePowerTelemetry> = OnceLock::new();
static EMBEDDED_PREFERRED_TRANSPORT: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn starts_with_any(lower: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| lower.starts_with(prefix))
}

fn is_excluded_cellular_or_virtual(lower: &str) -> bool {
    starts_with_any(lower, EXCLUDED_CELLULAR_OR_VIRTUAL_PREFIXES)
}

const fn is_link_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80,
    }
}

/// Ranks an OS network interface name Ethernet-first for low-latency cluster sharding:
/// - `0` ([`IFACE_PRIORITY_ETHERNET`]): `eth*`, `enx*`, `eno*`, `enp*`, `ens*`
/// - `1` ([`IFACE_PRIORITY_USB_LAN`]): `usb*`, `rndis*`, `ncm*`
/// - `2` ([`IFACE_PRIORITY_WIFI`]): `wlan*`, `wlp*`, `wl*`, `en*`, `ap*`
/// - `3` ([`IFACE_PRIORITY_OTHER`]): other non-loopback LAN/overlay interfaces (`tailscale*`, `wg*`, `bridge*`)
/// - `4` ([`IFACE_PRIORITY_CELLULAR_OR_TUNNEL`]): `rmnet*`, `ccmni*`, `pdp_ip*`, `tun*`, `utun*`, `docker*`, `veth*`
/// - `u8::MAX` ([`IFACE_PRIORITY_SKIP`]): `lo`, `lo0`, or blank names
#[must_use]
pub fn network_interface_priority(name: &str) -> u8 {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "lo" || lower == "lo0" || lower == "*" {
        return IFACE_PRIORITY_SKIP;
    }
    if starts_with_any(&lower, ETHERNET_PREFIXES) {
        return IFACE_PRIORITY_ETHERNET;
    }
    if starts_with_any(&lower, USB_LAN_PREFIXES) {
        return IFACE_PRIORITY_USB_LAN;
    }
    if starts_with_any(&lower, WIFI_PREFIXES) {
        return IFACE_PRIORITY_WIFI;
    }
    if starts_with_any(&lower, TUNNEL_PREFIXES) || is_excluded_cellular_or_virtual(&lower) {
        return IFACE_PRIORITY_CELLULAR_OR_TUNNEL;
    }
    IFACE_PRIORITY_OTHER
}

/// Maps an OS network interface name to its canonical wire transport string when unambiguous.
#[must_use]
pub fn classify_interface_transport(name: &str) -> Option<&'static str> {
    match network_interface_priority(name) {
        IFACE_PRIORITY_ETHERNET => Some(TRANSPORT_KIND_ETHERNET),
        IFACE_PRIORITY_USB_LAN => Some(TRANSPORT_KIND_USB),
        IFACE_PRIORITY_WIFI => Some(TRANSPORT_KIND_WIFI),
        _ => None,
    }
}

/// Returns the shared [`SharedDevicePowerTelemetry`] handle attached to embedded [`ServeConfig`] instances.
#[must_use]
pub fn embedded_device_power_handle() -> SharedDevicePowerTelemetry {
    Arc::clone(EMBEDDED_DEVICE_POWER.get_or_init(new_device_power_handle))
}

fn preferred_transport_mutex() -> &'static Mutex<Option<String>> {
    EMBEDDED_PREFERRED_TRANSPORT.get_or_init(|| Mutex::new(None))
}

/// Sets or clears an explicit preferred LAN transport label (e.g. `"wifi_6ghz"`, `"ethernet"`) for embedded telemetry.
pub fn set_embedded_preferred_transport(transport: Option<String>) {
    let normalized = transport.and_then(|raw| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() == raw.len() {
            Some(raw)
        } else {
            Some(trimmed.to_owned())
        }
    });
    *preferred_transport_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = normalized;
    let handle = embedded_device_power_handle();
    let mut guard = handle
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref mut current) = *guard {
        current.preferred_transport = resolve_preferred_transport_label();
    }
}

/// Directly writes or clears the embedded server's live [`DevicePowerTelemetryDto`] snapshot.
pub fn update_embedded_device_power(snapshot: Option<DevicePowerTelemetryDto>) {
    let handle = embedded_device_power_handle();
    *handle
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = snapshot;
}

fn resolve_preferred_transport_label() -> Option<String> {
    let explicit = preferred_transport_mutex()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if explicit.is_some() {
        return explicit;
    }
    discover_host_network_interfaces()
        .into_iter()
        .find_map(|(iface, _ip)| classify_interface_transport(&iface).map(str::to_owned))
}

/// Converts a [`MobileDeviceTelemetryDto`] into a [`DevicePowerTelemetryDto`] for `GET /v1/flm/capabilities`.
#[must_use]
pub fn mobile_telemetry_to_device_power(
    telemetry: MobileDeviceTelemetryDto,
    preferred_transport: Option<String>,
) -> DevicePowerTelemetryDto {
    DevicePowerTelemetryDto {
        battery_percent: telemetry.battery_percent.min(100),
        is_charging: telemetry.is_plugged_in,
        thermal_status_level: telemetry.thermal_status,
        thermal_throttling: telemetry.thermal_status >= THERMAL_STATUS_SEVERE,
        preferred_transport,
    }
}

/// Updates live mobile guardrail telemetry AND publishes `device_power` to embedded `GET /v1/flm/capabilities`.
#[must_use]
pub fn update_embedded_server_mobile_telemetry(
    telemetry: MobileDeviceTelemetryDto,
) -> MobileAdmissionDecision {
    let decision = apply_mobile_guardrail_telemetry(telemetry);
    let power = mobile_telemetry_to_device_power(telemetry, resolve_preferred_transport_label());
    update_embedded_device_power(Some(power));
    decision
}

/// Builds advertised `http://<ip>:<port>` URLs ordered strictly Ethernet -> USB-LAN -> Wi-Fi -> overlay -> tunnel (`L106.I.1`).
#[must_use]
pub fn build_advertised_urls_for_interfaces(
    host: &str,
    port: u16,
    interfaces: &[(String, IpAddr)],
) -> Vec<String> {
    let mut urls = vec![format!("http://127.0.0.1:{port}")];
    let is_wildcard = host == "0.0.0.0" || host == "::";
    if !is_wildcard {
        let explicit = format!("http://{host}:{port}");
        if !urls.contains(&explicit) {
            urls.push(explicit);
        }
        return urls;
    }

    let mut ranked: Vec<(u8, u8, usize, String)> = Vec::new();
    for (idx, (iface_name, ip)) in interfaces.iter().enumerate() {
        if ip.is_loopback() || ip.is_unspecified() || is_link_local_ip(*ip) {
            continue;
        }
        let lower = iface_name.trim().to_ascii_lowercase();
        let priority = network_interface_priority(&lower);
        if priority == IFACE_PRIORITY_SKIP || is_excluded_cellular_or_virtual(&lower) {
            continue;
        }
        let is_lan_or_usb = matches!(
            priority,
            IFACE_PRIORITY_ETHERNET | IFACE_PRIORITY_USB_LAN | IFACE_PRIORITY_WIFI
        );
        let is_vpn_or_tailscale =
            starts_with_any(&lower, TUNNEL_PREFIXES) || starts_with_any(&lower, MESH_VPN_PREFIXES);
        let is_private_or_cgnat = match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                v4.is_private() || (octets[0] == 100 && (64..=127).contains(&octets[1]))
            }
            IpAddr::V6(v6) => !v6.is_loopback() && !v6.is_unspecified(),
        };
        if is_lan_or_usb || is_vpn_or_tailscale || is_private_or_cgnat {
            let formatted = match ip {
                IpAddr::V4(v4) => format!("http://{v4}:{port}"),
                IpAddr::V6(v6) => format!("http://[{v6}]:{port}"),
            };
            let family_rank = u8::from(ip.is_ipv6());
            ranked.push((priority, family_rank, idx, formatted));
        }
    }

    ranked.sort_by_key(|&(priority, family_rank, idx, _)| (priority, family_rank, idx));
    for (_priority, _family, _idx, formatted) in ranked {
        if !urls.contains(&formatted) {
            urls.push(formatted);
        }
    }
    urls
}

/// Builds 1-click shell environment export snippets (`ANTHROPIC_BASE_URL`, `OPENAI_BASE_URL`, `OLLAMA_HOST`) (`L106.I.1`).
#[must_use]
pub fn build_connection_env_snippets(base_url: &str, bearer_secret: &str) -> Vec<String> {
    let trimmed = base_url.trim_end_matches('/');
    vec![
        format!("export ANTHROPIC_BASE_URL=\"{trimmed}\" ANTHROPIC_API_KEY=\"{bearer_secret}\""),
        format!("export OPENAI_BASE_URL=\"{trimmed}/v1\" OPENAI_API_KEY=\"{bearer_secret}\""),
        format!("export OLLAMA_HOST=\"{trimmed}\" FLM_API_KEY=\"{bearer_secret}\""),
        format!(
            "claude mcp add --transport http ferrislm \"{trimmed}/mcp\" --header \"Authorization: Bearer {bearer_secret}\""
        ),
    ]
}

#[derive(Debug, Clone)]
struct ProcRouteEntry {
    iface: String,
    dest_net: u32,
    mask_net: u32,
    prefix_len: u32,
    is_on_link: bool,
    metric: u32,
    priority: u8,
}

fn parse_proc_route_hex_ipv4(hex_word: &str) -> Option<u32> {
    match u32::from_str_radix(hex_word.trim(), 16) {
        Ok(host_order) => Some(u32::from_be_bytes(host_order.to_ne_bytes())),
        Err(err) => {
            tracing::trace!(error = %err, hex_word, "skipping malformed /proc/net/route hex field");
            None
        }
    }
}

fn parse_proc_route_entries(proc_route: &str, down_ifaces: &[String]) -> Vec<ProcRouteEntry> {
    let mut entries = Vec::new();
    for line in proc_route.lines().skip(1) {
        let mut cols = line.split_ascii_whitespace();
        let (Some(iface), Some(dest_hex), Some(gw_hex), Some(flags_hex)) =
            (cols.next(), cols.next(), cols.next(), cols.next())
        else {
            continue;
        };
        let priority = network_interface_priority(iface);
        if priority == IFACE_PRIORITY_SKIP {
            continue;
        }
        if down_ifaces
            .iter()
            .any(|down| down.eq_ignore_ascii_case(iface))
        {
            continue;
        }
        let _refcnt = cols.next();
        let _use_cnt = cols.next();
        let Some(metric_str) = cols.next() else {
            continue;
        };
        let Some(mask_hex) = cols.next() else {
            continue;
        };
        let Ok(flags) = u32::from_str_radix(flags_hex, 16) else {
            continue;
        };
        if (flags & RTF_UP) == 0 || (flags & RTF_REJECT) != 0 {
            continue;
        }
        let (Some(dest_net), Some(gw_net), Some(mask_net)) = (
            parse_proc_route_hex_ipv4(dest_hex),
            parse_proc_route_hex_ipv4(gw_hex),
            parse_proc_route_hex_ipv4(mask_hex),
        ) else {
            continue;
        };
        let metric = match metric_str.parse::<u32>() {
            Ok(val) => val,
            Err(err) => {
                tracing::trace!(error = %err, "non-integer route metric; defaulting to u16::MAX");
                u32::from(u16::MAX)
            }
        };
        entries.push(ProcRouteEntry {
            iface: iface.to_owned(),
            dest_net,
            mask_net,
            prefix_len: mask_net.count_ones(),
            is_on_link: gw_net == 0,
            metric,
            priority,
        });
    }
    entries
}

fn parse_fib_trie_local_ipv4s(fib_trie: &str) -> Vec<Ipv4Addr> {
    let mut locals = Vec::new();
    let mut pending_leaf: Option<Ipv4Addr> = None;
    for raw_line in fib_trie.lines() {
        let trimmed = raw_line.trim();
        if let Some(ip_str) = trimmed.strip_prefix(FIB_TRIE_LEAF_PREFIX) {
            pending_leaf = match ip_str.trim().parse::<Ipv4Addr>() {
                Ok(addr) => Some(addr),
                Err(err) => {
                    tracing::trace!(error = %err, "skipping non-IPv4 fib_trie leaf");
                    None
                }
            };
        } else if trimmed == FIB_TRIE_LOCAL_HOST_MARKER {
            if let Some(addr) = pending_leaf.take()
                && !addr.is_loopback()
                && !addr.is_unspecified()
                && !addr.is_link_local()
                && !locals.contains(&addr)
            {
                locals.push(addr);
            }
        } else if !trimmed.starts_with('/') {
            pending_leaf = None;
        }
    }
    locals
}

/// Pure-Rust parser joining Linux/Android `/proc/net/fib_trie` local host IPv4 addresses with
/// `/proc/net/route` interface bindings, ranked strictly Ethernet -> USB-LAN -> Wi-Fi -> other -> cellular/tunnel.
#[must_use]
pub fn parse_proc_net_ipv4_interfaces(
    fib_trie: &str,
    proc_route: &str,
    down_ifaces: &[String],
) -> Vec<(String, IpAddr)> {
    let routes = parse_proc_route_entries(proc_route, down_ifaces);
    let local_ips = parse_fib_trie_local_ipv4s(fib_trie);
    let mut matched: Vec<(u8, String, Ipv4Addr)> = Vec::new();

    for ip in local_ips {
        let ip_u32 = u32::from_be_bytes(ip.octets());
        let best_route = routes
            .iter()
            .filter(|r| r.prefix_len > 0 && (ip_u32 & r.mask_net) == (r.dest_net & r.mask_net))
            .max_by(|a, b| {
                a.is_on_link
                    .cmp(&b.is_on_link)
                    .then_with(|| a.prefix_len.cmp(&b.prefix_len))
                    .then_with(|| b.metric.cmp(&a.metric))
                    .then_with(|| b.priority.cmp(&a.priority))
            });
        if let Some(route) = best_route {
            matched.push((route.priority, route.iface.clone(), ip));
        }
    }

    matched.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.octets().cmp(&b.2.octets()))
    });
    matched
        .into_iter()
        .map(|(_prio, iface, v4)| (iface, IpAddr::V4(v4)))
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn read_sysfs_down_interfaces() -> Vec<String> {
    let entries = match std::fs::read_dir(SYS_CLASS_NET_DIR) {
        Ok(dir) => dir,
        Err(err) => {
            tracing::trace!(error = %err, "unable to read /sys/class/net");
            return Vec::new();
        }
    };
    let mut down = Vec::new();
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "skipping unreadable /sys/class/net entry");
                continue;
            }
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let operstate_path = entry.path().join("operstate");
        match std::fs::read_to_string(&operstate_path) {
            Ok(state) if state.trim().eq_ignore_ascii_case("down") => {
                down.push(name);
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, iface = %name, "operstate unreadable");
            }
        }
    }
    down
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn discover_linux_proc_interfaces() -> Vec<(String, IpAddr)> {
    let fib_trie = match std::fs::read_to_string(PROC_NET_FIB_TRIE_PATH) {
        Ok(text) => text,
        Err(err) => {
            tracing::trace!(error = %err, "failed reading /proc/net/fib_trie");
            return Vec::new();
        }
    };
    let proc_route = match std::fs::read_to_string(PROC_NET_ROUTE_PATH) {
        Ok(text) => text,
        Err(err) => {
            tracing::trace!(error = %err, "failed reading /proc/net/route");
            return Vec::new();
        }
    };
    let down_ifaces = read_sysfs_down_interfaces();
    parse_proc_net_ipv4_interfaces(&fib_trie, &proc_route, &down_ifaces)
}

/// Discovers active non-loopback network interfaces ordered Ethernet -> USB-LAN -> Wi-Fi -> other -> tunnel.
///
/// Uses pure-Rust `/proc/net/fib_trie`, `/proc/net/route`, and `/sys/class/net` inspection on
/// Linux/Android (zero `unsafe`), falling back to outbound UDP routing probes on other platforms.
#[must_use]
pub fn discover_host_network_interfaces() -> Vec<(String, IpAddr)> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let proc_discovered = discover_linux_proc_interfaces();
        if !proc_discovered.is_empty() {
            return proc_discovered;
        }
    }

    let mut discovered = Vec::new();
    for (label, target) in [
        ("wlan0", "192.168.1.1:80"),
        ("wlan0", "10.0.0.1:80"),
        ("tun0", "100.100.100.100:80"),
    ] {
        match std::net::UdpSocket::bind("0.0.0.0:0") {
            Ok(sock) => match sock.connect(target) {
                Ok(()) => match sock.local_addr() {
                    Ok(local)
                        if !local.ip().is_loopback()
                            && !local.ip().is_unspecified()
                            && !is_link_local_ip(local.ip()) =>
                    {
                        if !discovered.iter().any(|(_n, ip)| *ip == local.ip()) {
                            discovered.push((label.to_owned(), local.ip()));
                        }
                    }
                    Ok(_) => {}
                    Err(err) => tracing::trace!(error = %err, "udp probe local_addr failed"),
                },
                Err(err) => tracing::trace!(error = %err, "udp probe connect failed"),
            },
            Err(err) => tracing::trace!(error = %err, "udp probe bind failed"),
        }
    }
    discovered.sort_by_key(|(name, ip)| (network_interface_priority(name), u8::from(ip.is_ipv6())));
    discovered
}

/// Parses raw `"name:secret"` / `"name=secret"` / `"secret"` specs into [`NamedApiKey`]s, skipping blank entries.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if any non-blank spec is malformed.
pub fn parse_named_api_key_specs(specs: &[String]) -> Result<Vec<NamedApiKey>, ChatError> {
    let mut named_api_keys = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed =
            NamedApiKey::parse_spec(trimmed, idx).map_err(|err| ChatError::InvalidArgument {
                reason: format!("Invalid named API key spec: {err}"),
            })?;
        named_api_keys.push(parsed);
    }
    Ok(named_api_keys)
}

/// Builds the [`ServeConfig`] for an embedded server instance given `placement` (`L84.A.8`, `L181.A`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] with [`ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY`] if `named_api_keys` is empty.
pub fn build_embedded_serve_config_for_peers(
    (host, port, unix_socket_trust_local_user): (&str, u16, bool),
    cors_origins: &[String],
    named_api_keys: Vec<NamedApiKey>,
    unix_socket_path: Option<PathBuf>,
    placement: PlacementConfig,
) -> Result<ServeConfig, ChatError> {
    if named_api_keys.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY.to_owned(),
        });
    }
    let mut cluster_peers = placement.peers.clone();
    for (idx, remote) in placement.remote.iter().enumerate() {
        let trimmed_remote_url = remote.url.trim_end_matches('/');
        if let Some(existing) = cluster_peers
            .iter_mut()
            .find(|p| p.url.trim_end_matches('/') == trimmed_remote_url)
        {
            existing.roles.layer_range_worker = true;
            if existing.layer_range.is_none() {
                existing.layer_range = Some(remote.layers);
            }
        } else {
            cluster_peers.push(ClusterPeerConfig {
                name: format!("pipeline-peer-{idx}"),
                url: remote.url.clone(),
                token_ref: remote.token_ref.clone(),
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(remote.layers),
            });
        }
    }
    Ok(ServeConfig {
        host: host.to_owned(),
        port,
        max_sessions: DEFAULT_EMBEDDED_MAX_CONCURRENT,
        max_queue_depth: DEFAULT_EMBEDDED_MAX_QUEUE,
        named_api_keys,
        unix_socket_path,
        unix_socket_auth_policy: if unix_socket_trust_local_user {
            UnixSocketAuthPolicy::TrustLocalUser
        } else {
            UnixSocketAuthPolicy::RequireBearerToken
        },
        cors_origins: cors_origins.to_vec(),
        cluster_routing_mode: placement.routing_mode,
        cluster_peers,
        placement,
        device_power: embedded_device_power_handle(),
        ..ServeConfig::default()
    })
}

fn header_ascii_str(val: &HeaderValue) -> Option<&str> {
    match val.to_str() {
        Ok(s) => Some(s.trim()).filter(|t| !t.is_empty()),
        Err(err) => {
            tracing::trace!(error = %err, "non-ASCII auth header");
            None
        }
    }
}

fn extract_mcp_bearer_or_header_token(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth_str) = headers
        .get(header::AUTHORIZATION)
        .and_then(header_ascii_str)
    {
        let mut parts = auth_str.split_ascii_whitespace();
        if let (Some(scheme), Some(token)) = (parts.next(), parts.next())
            && scheme.eq_ignore_ascii_case(BEARER_PREFIX)
            && !token.is_empty()
        {
            return Some(token);
        }
    }
    headers
        .get(HEADER_X_API_KEY)
        .or_else(|| headers.get(HEADER_X_MCP_TOKEN))
        .and_then(header_ascii_str)
}

/// Validates bearer token authentication for loopback MCP tool dispatch (`/mcp`) (`L168.A.3`).
///
/// # Errors
/// Returns [`StatusCode::UNAUTHORIZED`] if an API key is configured and the request lacks a matching token.
pub fn validate_loopback_mcp_bearer_token(
    headers: &HeaderMap,
    expected_api_key: Option<&str>,
    named_api_keys: &[NamedApiKey],
    is_trusted_unix_socket: bool,
) -> Result<(), StatusCode> {
    if is_trusted_unix_socket {
        return Ok(());
    }
    let configured_single = expected_api_key.map(str::trim).filter(|k| !k.is_empty());
    if configured_single.is_none() && named_api_keys.is_empty() {
        return Ok(());
    }
    let presented = extract_mcp_bearer_or_header_token(headers).ok_or(StatusCode::UNAUTHORIZED)?;
    if configured_single == Some(presented) {
        return Ok(());
    }
    if named_api_keys
        .iter()
        .any(|k| k.secret == presented && k.quota.allow_mcp)
    {
        return Ok(());
    }
    Err(StatusCode::UNAUTHORIZED)
}

#[derive(serde::Serialize)]
struct McpAuthErrorDetail {
    message: &'static str,
    #[serde(rename = "type")]
    error_type: &'static str,
}

#[derive(serde::Serialize)]
struct McpAuthErrorEnvelope {
    error: McpAuthErrorDetail,
}

fn mcp_unauthorized_response(status: StatusCode) -> Response {
    let body = McpAuthErrorEnvelope {
        error: McpAuthErrorDetail {
            message: "Invalid or missing Bearer token for /mcp endpoint",
            error_type: "authentication_error",
        },
    };
    (status, Json(body)).into_response()
}

/// Attaches the mobile thermal/battery admission middleware onto `server.router()`.
pub fn build_embedded_router(server: &Arc<Server>) -> Router {
    server.router().layer(axum::middleware::from_fn(
        mobile_admission_and_header_middleware,
    ))
}

/// Wraps `router` with `/mcp` bearer-token enforcement (`L168.A.3`).
pub fn wrap_embedded_router_with_mcp_auth(
    router: Router,
    api_key: Option<String>,
    named_keys: Arc<[NamedApiKey]>,
    trust_unix_socket: bool,
) -> Router {
    router.layer(axum::middleware::from_fn(
        move |req: Request, next: Next| {
            let api_key = api_key.clone();
            let named_keys = Arc::clone(&named_keys);
            async move {
                if req.uri().path().starts_with(PATH_MCP_PREFIX) {
                    let is_uds = trust_unix_socket
                        && req.extensions().get::<TransportSource>()
                            == Some(&TransportSource::UnixDomainSocket);
                    if let Err(status) = validate_loopback_mcp_bearer_token(
                        req.headers(),
                        api_key.as_deref(),
                        &named_keys,
                        is_uds,
                    ) {
                        return mcp_unauthorized_response(status);
                    }
                }
                next.run(req).await
            }
        },
    ))
}

static ACTIVE_EMBEDDED_LISTENER_GEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Runs embedded TCP and optional Unix domain socket listeners until `shutdown_rx` signals `true`.
pub async fn run_embedded_listeners(
    tcp_listener: tokio::net::TcpListener,
    #[cfg(unix)] unix_listener: Option<tokio::net::UnixListener>,
    router: Router,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let listener_gen = ACTIVE_EMBEDDED_LISTENER_GEN
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
        .wrapping_add(1);
    #[cfg(unix)]
    let unix_handle = unix_listener.map(|u_listener| {
        let u_router = router
            .clone()
            .layer(axum::Extension(TransportSource::UnixDomainSocket));
        let u_rx = shutdown_rx.clone();
        tokio::spawn(async move {
            if let Err(err) = crate::run_unix_server(u_listener, u_router, u_rx).await {
                tracing::warn!("Unix socket server error: {err}");
            }
        })
    });

    let serve_fut = axum::serve(
        tcp_listener,
        router.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        if let Err(err) = shutdown_rx.wait_for(|&v| v).await {
            tracing::debug!("shutdown watch closed: {err}");
        }
    });

    if let Err(err) = serve_fut.await {
        tracing::error!("embedded TCP server error: {err}");
    }

    #[cfg(unix)]
    if let Some(h) = unix_handle {
        h.abort();
    }
    // Clear opt-in GPU pre-wake only if no newer embedded server generation replaced this listener.
    if ACTIVE_EMBEDDED_LISTENER_GEN.load(std::sync::atomic::Ordering::Acquire) == listener_gen {
        super::mobile_policy::set_embedded_gpu_prewake_opt_in(false);
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    use axum::{body::Body, http::Request};
    use flm_common::GenerationConfig;
    use flm_config::placement::PlacementConfig;
    use tower::ServiceExt as _;

    use super::*;
    use crate::{
        CapabilitiesResponse,
        backend::{ChatTemplateStyleError, InferenceBackend, ModelDescriptor},
        embedded::mobile_policy::set_embedded_server_mobile_policy,
        names::{MOCK_ADAPTER_NAME, PATH_V1_FLM_CAPABILITIES},
    };

    #[derive(Debug)]
    struct StubEmbeddedBackend(&'static str);

    impl InferenceBackend for StubEmbeddedBackend {
        fn model_name(&self) -> &str {
            self.0
        }

        fn chat_template_style(
            &self,
        ) -> Result<flm_tokenizer::ChatTemplateStyle, ChatTemplateStyleError> {
            Ok(flm_tokenizer::ChatTemplateStyle::ChatMl)
        }

        fn model_descriptor(&self) -> ModelDescriptor {
            ModelDescriptor::unknown()
        }

        fn max_context_length(&self) -> Option<usize> {
            Some(4096)
        }

        fn adapter_name(&self) -> String {
            MOCK_ADAPTER_NAME.to_owned()
        }

        fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1])
        }

        fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok(String::new())
        }

        fn default_gen_config(&self) -> GenerationConfig {
            GenerationConfig::default()
        }

        fn generate_stream(
            &self,
            _prompt: &str,
            _config: Option<&GenerationConfig>,
            _max_tokens: Option<usize>,
            _seed: Option<u64>,
            _greedy: bool,
            _callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
        ) -> Result<String, String> {
            Ok(String::new())
        }
    }

    fn proc_hex(ip: Ipv4Addr) -> String {
        format!("{:08X}", u32::from_ne_bytes(ip.octets()))
    }

    #[test]
    fn test_network_interface_priority_orders_ethernet_then_usb_then_wifi_then_cellular() {
        for eth in ["eth0", "enx00e04c680001", "eno1", "enp4s0", "ens3", "ETH1"] {
            assert_eq!(
                network_interface_priority(eth),
                IFACE_PRIORITY_ETHERNET,
                "{eth}"
            );
            assert_eq!(
                classify_interface_transport(eth),
                Some(TRANSPORT_KIND_ETHERNET)
            );
        }
        for usb in ["usb0", "rndis0", "ncm0", "USB1"] {
            assert_eq!(
                network_interface_priority(usb),
                IFACE_PRIORITY_USB_LAN,
                "{usb}"
            );
            assert_eq!(classify_interface_transport(usb), Some(TRANSPORT_KIND_USB));
        }
        for wifi in ["wlan0", "wlp2s0", "wl0", "en0", "en5", "ap0"] {
            assert_eq!(
                network_interface_priority(wifi),
                IFACE_PRIORITY_WIFI,
                "{wifi}"
            );
            assert_eq!(
                classify_interface_transport(wifi),
                Some(TRANSPORT_KIND_WIFI)
            );
        }
        for other in ["tailscale0", "wg0", "bridge100"] {
            assert_eq!(
                network_interface_priority(other),
                IFACE_PRIORITY_OTHER,
                "{other}"
            );
            assert_eq!(classify_interface_transport(other), None);
        }
        for deprio in [
            "rmnet_data0",
            "ccmni0",
            "pdp_ip0",
            "tun0",
            "utun3",
            "docker0",
            "veth9",
        ] {
            assert_eq!(
                network_interface_priority(deprio),
                IFACE_PRIORITY_CELLULAR_OR_TUNNEL,
                "{deprio}"
            );
        }
        for skip in ["lo", "lo0", "", "  "] {
            assert_eq!(
                network_interface_priority(skip),
                IFACE_PRIORITY_SKIP,
                "{skip:?}"
            );
        }
    }

    #[test]
    fn test_build_advertised_urls_ranks_ethernet_usb_wifi_tailscale_tun_and_skips_cellular() {
        let interfaces = vec![
            ("lo".to_owned(), IpAddr::V4(Ipv4Addr::LOCALHOST)),
            (
                "rmnet_data0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(10, 88, 1, 9)),
            ),
            (
                "pdp_ip0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(10, 99, 2, 3)),
            ),
            ("tun0".to_owned(), IpAddr::V4(Ipv4Addr::new(100, 90, 0, 7))),
            (
                "tailscale0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(100, 64, 1, 5)),
            ),
            (
                "wlan0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)),
            ),
            (
                "rndis0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(192, 168, 42, 129)),
            ),
            (
                "enx00e04c680001".to_owned(),
                IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 1, 0, 0, 0, 20)),
            ),
            (
                "eth0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(192, 168, 10, 20)),
            ),
            (
                "eth0".to_owned(),
                IpAddr::V4(Ipv4Addr::new(169, 254, 10, 5)),
            ),
        ];

        let urls = build_advertised_urls_for_interfaces("0.0.0.0", 8080, &interfaces);
        assert_eq!(
            urls,
            vec![
                "http://127.0.0.1:8080",
                "http://192.168.10.20:8080",
                "http://[fd00:0:0:1::14]:8080",
                "http://192.168.42.129:8080",
                "http://192.168.1.42:8080",
                "http://100.64.1.5:8080",
                "http://100.90.0.7:8080",
            ]
        );
    }

    #[test]
    fn test_parse_proc_net_ipv4_interfaces_ranks_wired_first_and_skips_down_links() {
        let fib_trie = "\
Main:
  +-- 10.0.0.0/8 2 0 2
     |-- 10.77.0.14
        /32 host LOCAL
  +-- 127.0.0.0/8 2 0 2
     |-- 127.0.0.1
        /32 host LOCAL
  +-- 192.168.0.0/16 2 0 2
     |-- 192.168.1.55
        /32 host LOCAL
     |-- 192.168.42.2
        /32 host LOCAL
     |-- 192.168.100.11
        /32 host LOCAL
     |-- 192.168.200.9
        /32 host LOCAL
";
        let mask24 = proc_hex(Ipv4Addr::new(255, 255, 255, 0));
        let zero = proc_hex(Ipv4Addr::UNSPECIFIED);
        let proc_route = format!(
            "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n\
             wlan0\t{}\t{zero}\t0001\t0\t0\t600\t{mask24}\t0\t0\t0\n\
             rmnet_data0\t{}\t{zero}\t0001\t0\t0\t100\t{mask24}\t0\t0\t0\n\
             usb0\t{}\t{zero}\t0001\t0\t0\t200\t{mask24}\t0\t0\t0\n\
             eth0\t{}\t{zero}\t0001\t0\t0\t100\t{mask24}\t0\t0\t0\n\
             eth1\t{}\t{zero}\t0001\t0\t0\t50\t{mask24}\t0\t0\t0\n",
            proc_hex(Ipv4Addr::new(192, 168, 1, 0)),
            proc_hex(Ipv4Addr::new(10, 77, 0, 0)),
            proc_hex(Ipv4Addr::new(192, 168, 42, 0)),
            proc_hex(Ipv4Addr::new(192, 168, 100, 0)),
            proc_hex(Ipv4Addr::new(192, 168, 200, 0)),
        );
        let down = vec!["eth1".to_owned()];
        let discovered = parse_proc_net_ipv4_interfaces(fib_trie, &proc_route, &down);
        assert_eq!(
            discovered,
            vec![
                (
                    "eth0".to_owned(),
                    IpAddr::V4(Ipv4Addr::new(192, 168, 100, 11))
                ),
                (
                    "usb0".to_owned(),
                    IpAddr::V4(Ipv4Addr::new(192, 168, 42, 2))
                ),
                (
                    "wlan0".to_owned(),
                    IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55))
                ),
                (
                    "rmnet_data0".to_owned(),
                    IpAddr::V4(Ipv4Addr::new(10, 77, 0, 14))
                ),
            ]
        );
        let advertised = build_advertised_urls_for_interfaces("0.0.0.0", 9000, &discovered);
        assert_eq!(
            advertised,
            vec![
                "http://127.0.0.1:9000",
                "http://192.168.100.11:9000",
                "http://192.168.42.2:9000",
                "http://192.168.1.55:9000",
            ]
        );
    }

    #[tokio::test]
    async fn test_embedded_capabilities_exposes_live_mobile_device_power_telemetry()
    -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        update_embedded_device_power(None);
        set_embedded_preferred_transport(None);
        set_embedded_server_mobile_policy(super::super::EmbeddedServerMobilePolicyDto::default());
        let key = NamedApiKey::parse_spec("phone:flm_sk_0123456789abcdef0123456789abcdef", 0)?;
        let custom_placement = PlacementConfig {
            gpu_prewake: true,
            p2p_shard_sharing: false,
            ..PlacementConfig::default()
        };
        let cfg = build_embedded_serve_config_for_peers(
            ("127.0.0.1", 0, true),
            &[],
            vec![key],
            None,
            custom_placement.clone(),
        )?;
        assert_eq!(cfg.placement, custom_placement);
        assert_eq!(cfg.models_dir, None);
        let server = Arc::new(Server::bind(
            "127.0.0.1:0",
            Arc::new(StubEmbeddedBackend("qwen3.5-4b")),
            cfg,
        )?);
        let router = build_embedded_router(&server);

        let initial_req = Request::builder()
            .uri(PATH_V1_FLM_CAPABILITIES)
            .header(
                header::AUTHORIZATION,
                "Bearer flm_sk_0123456789abcdef0123456789abcdef",
            )
            .body(Body::empty())?;
        let initial_resp = router.clone().oneshot(initial_req).await?;
        assert_eq!(initial_resp.status(), StatusCode::OK);
        let initial_bytes = axum::body::to_bytes(initial_resp.into_body(), 65_536).await?;
        let initial_text = std::str::from_utf8(&initial_bytes)?;
        assert!(
            !initial_text.contains("device_power"),
            "device_power must be omitted before mobile telemetry is reported: {initial_text}"
        );

        set_embedded_preferred_transport(Some("ethernet".to_owned()));
        let decision = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
            thermal_status: THERMAL_STATUS_SEVERE,
            battery_percent: 82,
            is_plugged_in: true,
            requested_speculative_depth: 4,
        });
        assert!(decision.allow_request);

        let live_req = Request::builder()
            .uri(PATH_V1_FLM_CAPABILITIES)
            .header(
                header::AUTHORIZATION,
                "Bearer flm_sk_0123456789abcdef0123456789abcdef",
            )
            .body(Body::empty())?;
        let live_resp = router.oneshot(live_req).await?;
        assert_eq!(live_resp.status(), StatusCode::OK);
        let live_bytes = axum::body::to_bytes(live_resp.into_body(), 65_536).await?;
        let caps: CapabilitiesResponse = serde_json::from_slice(&live_bytes)?;
        assert_eq!(
            caps.device_power,
            Some(DevicePowerTelemetryDto {
                battery_percent: 82,
                is_charging: true,
                thermal_status_level: THERMAL_STATUS_SEVERE,
                thermal_throttling: true,
                preferred_transport: Some("ethernet".to_owned()),
            })
        );

        // Reset shared test state cleanly.
        let reset = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto::default());
        assert!(reset.allow_request);
        set_embedded_preferred_transport(None);
        update_embedded_device_power(None);
        Ok(())
    }
}
