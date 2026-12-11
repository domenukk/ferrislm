//! SHA-256 leaf TLS certificate pinning for paired cluster peers (`[placement].peers[].tls_cert_fp`).
//!
//! Enforces `docs/design/serve.md` §16.17.2: when a [`flm_config::placement::ClusterPeerConfig`]
//! specifies `tls_cert_fp` (`"sha256:<64-hex>"` or `<64-hex>`), outbound HTTPS probes and
//! forwarded inference requests verify the server's leaf X.509 certificate DER digest in
//! constant time andVerify TLS 1.2/1.3 handshake signatures via `rustls`'s `ring` provider.

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use rustls::{
    DigitallySignedStruct, Error as RustlsError, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use sha2::{Digest, Sha256};

use crate::{auth_keys::constant_time_eq, cluster_pool::ensure_rustls_crypto_provider};

/// Parses a `tls_cert_fp` string (`"sha256:<64-hex>"` or `<64-hex>`, optional `:` separators)
/// into a 32-byte expected SHA-256 digest.
///
/// # Errors
/// Returns an error message when the fingerprint is empty, non-hex, or not 32 bytes (`64` hex digits).
pub fn parse_sha256_cert_fingerprint(raw: &str) -> Result<[u8; 32], String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    let cleaned: String = hex_part.chars().filter(|c| *c != ':').collect();
    let decoded =
        hex::decode(&cleaned).map_err(|err| format!("invalid hex in tls_cert_fp: {err}"))?;
    <[u8; 32]>::try_from(decoded.as_slice()).map_err(|_slice_err| {
        format!(
            "tls_cert_fp must decode to 32 bytes (SHA-256), got {} bytes",
            decoded.len()
        )
    })
}

#[derive(Debug)]
struct PinnedLeafCertVerifier {
    expected_sha256: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl PinnedLeafCertVerifier {
    fn new(expected_sha256: [u8; 32]) -> Self {
        Self {
            expected_sha256,
            provider: Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
        }
    }
}

impl ServerCertVerifier for PinnedLeafCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let actual_digest = Sha256::digest(end_entity.as_ref());
        if constant_time_eq(actual_digest.as_slice(), &self.expected_sha256) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(RustlsError::General(
                "cluster peer leaf TLS certificate SHA-256 fingerprint mismatch".to_owned(),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Builds a `reqwest::Client` pinned to `tls_cert_fp` (SHA-256 leaf certificate digest).
///
/// # Errors
/// Returns an error description if `tls_cert_fp` is malformed or the TLS client fails to build.
pub fn build_pinned_peer_http_client(
    tls_cert_fp: &str,
    connect_timeout: Duration,
    request_timeout: Option<Duration>,
) -> Result<reqwest::Client, String> {
    ensure_rustls_crypto_provider();
    let expected = parse_sha256_cert_fingerprint(tls_cert_fp)?;
    let verifier = Arc::new(PinnedLeafCertVerifier::new(expected));
    let tls_cfg = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    let mut builder = reqwest::Client::builder()
        .use_preconfigured_tls(tls_cfg)
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(connect_timeout);
    if let Some(total) = request_timeout {
        builder = builder.timeout(total);
    }
    builder
        .build()
        .map_err(|err| format!("failed building pinned TLS peer client: {err}"))
}

/// Validates outbound cluster peer transport invariants (`B-06`, `docs/design/serve.md` §16.17.2):
/// - Rejects malformed URLs, embedded userinfo (`@`), and authority backslashes (`\`).
/// - Requires `https://` whenever `tls_cert_fp` is `Some(...)`.
/// - Refuses transmitting `Authorization: Bearer` tokens over cleartext `http://` to non-loopback hosts.
///
/// # Errors
/// Returns a human-readable error message when any transport security invariant is violated.
pub fn validate_cluster_peer_transport(
    raw_url: &str,
    tls_cert_fp: Option<&str>,
    has_bearer_token: bool,
) -> Result<(), String> {
    let Some((scheme, host, _port)) = canonical_peer_origin(raw_url) else {
        return Err(format!("invalid cluster peer URL '{raw_url}'"));
    };
    if tls_cert_fp.is_some() && scheme != "https" {
        return Err(format!(
            "cluster peer URL '{raw_url}' must use https:// when tls_cert_fp is configured"
        ));
    }
    if has_bearer_token && scheme != "https" && !crate::config::is_loopback_host(&host) {
        return Err(format!(
            "refusing to transmit Authorization: Bearer token over cleartext HTTP to non-loopback host '{host}'"
        ));
    }
    Ok(())
}

/// Normalizes a base URL (`scheme://host[:port]`) for peer allowlist comparison.
#[must_use]
pub fn canonical_peer_origin(raw_url: &str) -> Option<(String, String, u16)> {
    let trimmed = raw_url.trim();
    let (scheme, after_scheme, default_port) = if trimmed
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
        && let Some(r) = trimmed.get(8..)
    {
        ("https", r, 443u16)
    } else if trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        && let Some(r) = trimmed.get(7..)
    {
        ("http", r, 80u16)
    } else {
        return None;
    };
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.contains('\\') {
        return None;
    }
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let (v6_host, after_bracket) = rest.split_once(']')?;
        let port = if let Some(p_str) = after_bracket.strip_prefix(':') {
            match p_str.parse::<u16>().as_ref() {
                Ok(&p) => p,
                Err(_parse_err) => 0,
            }
        } else {
            default_port
        };
        if port == 0 {
            return None;
        }
        (v6_host.to_ascii_lowercase(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = match p_str.parse::<u16>().as_ref() {
            Ok(&p) => p,
            Err(_parse_err) => 0,
        };
        if port == 0 {
            return None;
        }
        (h.to_ascii_lowercase(), port)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };
    (!host.is_empty()).then(|| (scheme.to_owned(), host, port))
}
