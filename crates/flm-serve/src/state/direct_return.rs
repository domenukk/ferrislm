//! Direct-return endpoint resolution and automatic backend attachment for [`AppState`].

#![forbid(unsafe_code)]

use std::{
    net::{IpAddr, SocketAddr, UdpSocket},
    sync::Arc,
};

use flm_runtime::ring_stream::{
    DirectReturnEndpoint, LAYER_RANGE_RETURN_PATH, RingStreamError, http_to_ws_endpoint,
    parse_ws_endpoint,
};

use super::AppState;

const LOOPBACK_IPV4_HOST: &str = "127.0.0.1";
const LOOPBACK_IPV6_URL_HOST: &str = "[::1]";

fn format_host_for_url(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    }
}

fn probe_local_ip_for_peer_url(peer_url: &str) -> Option<IpAddr> {
    let ws_url = match http_to_ws_endpoint(peer_url, LAYER_RANGE_RETURN_PATH) {
        Ok(u) => u,
        Err(err) => {
            tracing::debug!(error = %err, peer = %peer_url, "Direct-return peer URL conversion failed");
            return None;
        }
    };
    let parsed = match parse_ws_endpoint(&ws_url) {
        Ok(p) => p,
        Err(err) => {
            tracing::debug!(error = %err, peer = %peer_url, "Direct-return peer URL parse failed");
            return None;
        }
    };
    let target_ip: IpAddr = match parsed.host.parse() {
        Ok(ip) => ip,
        Err(err) => {
            tracing::debug!(error = %err, host = %parsed.host, "Direct-return route probe requires numeric peer IP");
            return None;
        }
    };
    let remote = SocketAddr::new(target_ip, parsed.port);
    let probe_bind = if remote.is_ipv6() {
        SocketAddr::from(([0_u16; 8], 0))
    } else {
        SocketAddr::from(([0_u8; 4], 0))
    };
    let udp = match UdpSocket::bind(probe_bind) {
        Ok(sock) => sock,
        Err(err) => {
            tracing::debug!(error = %err, peer = %peer_url, "UDP direct-return IP probe bind failed");
            return None;
        }
    };
    if let Err(err) = udp.connect(remote) {
        tracing::debug!(error = %err, peer = %peer_url, "UDP direct-return route lookup failed");
        return None;
    }
    match udp.local_addr() {
        Ok(local) => Some(local.ip()),
        Err(err) => {
            tracing::debug!(error = %err, peer = %peer_url, "UDP direct-return local_addr failed");
            None
        }
    }
}

impl AppState {
    fn resolve_direct_return_host(&self) -> Option<String> {
        let trimmed = self.config.host.trim();
        if trimmed.is_empty() {
            return None;
        }
        let unbracketed = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        let bind_ip = match unbracketed.parse::<IpAddr>() {
            Ok(ip) => ip,
            Err(err) => {
                tracing::trace!(error = %err, host = %trimmed, "Direct-return host is non-IP hostname");
                return Some(format_host_for_url(trimmed));
            }
        };
        if !bind_ip.is_unspecified() {
            return Some(format_host_for_url(unbracketed));
        }
        let mut first_non_loopback: Option<&str> = None;
        let mut has_ipv6_loopback = false;
        let mut peer_count = 0usize;
        for url in self
            .config
            .cluster_peers
            .iter()
            .map(|p| p.url.as_str())
            .chain(self.placement.peers.iter().map(|p| p.url.as_str()))
            .chain(self.placement.remote.iter().map(|p| p.url.as_str()))
        {
            peer_count = peer_count.saturating_add(1);
            if let Some(host) = crate::config::extract_host_from_url(url) {
                if !crate::config::is_loopback_host(host) {
                    first_non_loopback = Some(url);
                    break;
                }
                if host.contains(':') {
                    has_ipv6_loopback = true;
                }
            }
        }
        if let Some(lan_url) = first_non_loopback {
            let local_ip = probe_local_ip_for_peer_url(lan_url)?;
            return Some(format_host_for_url(&local_ip.to_string()));
        }
        let use_v6 =
            (peer_count > 0 && has_ipv6_loopback) || (peer_count == 0 && bind_ip.is_ipv6());
        Some(
            if use_v6 {
                LOOPBACK_IPV6_URL_HOST
            } else {
                LOOPBACK_IPV4_HOST
            }
            .to_owned(),
        )
    }

    pub(super) fn attach_backend_direct_return(&self) {
        if self.config.port == 0 || self.config.host.trim().is_empty() {
            return;
        }
        let bearer_token = self
            .config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_owned)
            .or_else(|| self.config.named_api_keys.first().map(|k| k.secret.clone()));
        let ep = match self.direct_return_endpoint(bearer_token) {
            Ok(endpoint) => endpoint,
            Err(err) => {
                tracing::debug!(error = %err, "Skipping backend direct_return auto-attachment");
                return;
            }
        };
        if ep.bearer_token().is_some()
            && self.config.tls_cert.is_none()
            && crate::config::extract_host_from_url(ep.http_peer_url())
                .is_some_and(|h| !crate::config::is_loopback_host(h))
        {
            tracing::debug!(
                url = %ep.return_ws_url(),
                "Skipping cleartext non-loopback direct_return auto-attachment with bearer auth"
            );
            return;
        }
        self.backend.attach_direct_return_endpoint(ep);
    }

    /// Build a [`DirectReturnEndpoint`] targeting this server's authenticated
    /// `GET /v1/flm/layer-range/return` route so `Phone 0` heads receive 1-hop tail deliveries
    /// directly through [`Self::direct_return_registry`].
    ///
    /// # Errors
    /// Returns [`RingStreamError::InvalidUrl`] if `host` or `port` is unset or unroutable.
    pub fn direct_return_endpoint(
        &self,
        bearer_token: Option<String>,
    ) -> Result<DirectReturnEndpoint, RingStreamError> {
        let scheme = if self.config.tls_cert.is_some() {
            "wss"
        } else {
            "ws"
        };
        let host =
            self.resolve_direct_return_host()
                .ok_or_else(|| RingStreamError::InvalidUrl {
                    url: self.config.host.clone(),
                    reason: "unable to resolve routable direct_return host".to_owned(),
                })?;
        let url = format!(
            "{scheme}://{host}:{}{LAYER_RANGE_RETURN_PATH}",
            self.config.port
        );
        DirectReturnEndpoint::new(url, bearer_token, Arc::clone(&self.direct_return_registry))
    }
}
