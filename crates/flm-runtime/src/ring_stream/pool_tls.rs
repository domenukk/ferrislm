//! TCP/TLS socket dialing, certificate-pin verification, and WebSocket handshake error mapping
//! for [`super::BinaryRingWsPool`].

use std::{
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use rustls::{
    DigitallySignedStruct, Error as RustlsError, RootCertStore, SignatureScheme,
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use sha2::{Digest as _, Sha256};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::TcpStream,
};
use tokio_rustls::{TlsConnector, client::TlsStream};
use tokio_tungstenite::tungstenite::Error as WsError;

use super::{ParsedWsEndpoint, RingStreamError, constant_time_eq_bytes};
use crate::remote_layer_range::REMOTE_LAYER_RANGE_CONNECT_TIMEOUT;

const STATUS_UPGRADE_REQUIRED: u16 = 426;

pub(super) enum RingSocket {
    Plain(TcpStream),
    Tls(Box<TlsStream<TcpStream>>),
}

impl AsyncRead for RingSocket {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(tcp) => Pin::new(tcp).poll_read(cx, buf),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for RingSocket {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        data: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(tcp) => Pin::new(tcp).poll_write(cx, data),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_write(cx, data),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(tcp) => Pin::new(tcp).poll_flush(cx),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(tcp) => Pin::new(tcp).poll_shutdown(cx),
            Self::Tls(tls) => Pin::new(tls.as_mut()).poll_shutdown(cx),
        }
    }
}

#[derive(Debug)]
struct PinnedWsCertVerifier {
    expected_sha256: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinnedWsCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let actual = Sha256::digest(end_entity.as_ref());
        if constant_time_eq_bytes(actual.as_slice(), &self.expected_sha256) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(RustlsError::General(
                "ring WebSocket peer TLS certificate SHA-256 fingerprint mismatch".to_owned(),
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

fn ensure_crypto_provider() {
    match CryptoProvider::install_default(rustls::crypto::aws_lc_rs::default_provider()) {
        Ok(()) => tracing::debug!("Installed rustls ring CryptoProvider for BinaryRingWsPool"),
        Err(err) => tracing::trace!(error = ?err, "rustls CryptoProvider already installed"),
    }
}

fn build_tls_connector(pinned_sha256: Option<[u8; 32]>) -> TlsConnector {
    ensure_crypto_provider();
    let cfg = if let Some(expected) = pinned_sha256 {
        let verifier = Arc::new(PinnedWsCertVerifier {
            expected_sha256: expected,
            provider: Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
        });
        rustls::ClientConfig::builder()
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_no_client_auth()
    } else {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth()
    };
    TlsConnector::from(Arc::new(cfg))
}

pub(super) async fn open_ring_socket(
    parsed: &ParsedWsEndpoint,
    raw_url: &str,
    pinned_sha256: Option<[u8; 32]>,
) -> Result<RingSocket, RingStreamError> {
    if pinned_sha256.is_some() && !parsed.tls {
        return Err(RingStreamError::InvalidUrl {
            url: raw_url.to_owned(),
            reason: "pinned TLS certificate fingerprint requires wss://".to_owned(),
        });
    }
    let target = parsed.socket_target();
    let connect_fut = TcpStream::connect(&target);
    let tcp = tokio::time::timeout(REMOTE_LAYER_RANGE_CONNECT_TIMEOUT, connect_fut)
        .await
        .map_err(|_elapsed| RingStreamError::Transport {
            url: raw_url.to_owned(),
            reason: format!("TCP connect to {target} timed out"),
        })?
        .map_err(|err| RingStreamError::Transport {
            url: raw_url.to_owned(),
            reason: format!("TCP connect to {target} failed: {err}"),
        })?;
    if let Err(err) = tcp.set_nodelay(true) {
        tracing::debug!(url = %raw_url, error = %err, "Failed setting TCP_NODELAY on ring socket");
    }
    if !parsed.tls {
        return Ok(RingSocket::Plain(tcp));
    }
    let server_name =
        ServerName::try_from(parsed.host.clone()).map_err(|err| RingStreamError::InvalidUrl {
            url: raw_url.to_owned(),
            reason: format!("invalid TLS SNI host '{}': {err}", parsed.host),
        })?;
    let connector = build_tls_connector(pinned_sha256);
    let tls_stream = tokio::time::timeout(
        REMOTE_LAYER_RANGE_CONNECT_TIMEOUT,
        connector.connect(server_name, tcp),
    )
    .await
    .map_err(|_elapsed| RingStreamError::Transport {
        url: raw_url.to_owned(),
        reason: "TLS handshake timed out".to_owned(),
    })?
    .map_err(|err| RingStreamError::Transport {
        url: raw_url.to_owned(),
        reason: format!("TLS handshake failed: {err}"),
    })?;
    Ok(RingSocket::Tls(Box::new(tls_stream)))
}

pub(super) fn map_ws_handshake_error(url: &str, err: WsError) -> RingStreamError {
    match err {
        WsError::Http(resp) => {
            let status = resp.status().as_u16();
            let reason = resp.body().as_ref().map_or_else(
                || resp.status().to_string(),
                |bytes| String::from_utf8_lossy(bytes).into_owned(),
            );
            RingStreamError::UpgradeRejected {
                url: url.to_owned(),
                status,
                reason,
            }
        }
        WsError::ConnectionClosed | WsError::AlreadyClosed | WsError::Protocol(_) => {
            RingStreamError::UpgradeRejected {
                url: url.to_owned(),
                status: STATUS_UPGRADE_REQUIRED,
                reason: format!("peer rejected WebSocket upgrade handshake: {err}"),
            }
        }
        WsError::Io(ref io_err)
            if matches!(
                io_err.kind(),
                io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset
            ) =>
        {
            RingStreamError::UpgradeRejected {
                url: url.to_owned(),
                status: STATUS_UPGRADE_REQUIRED,
                reason: format!("peer closed socket during WebSocket upgrade: {io_err}"),
            }
        }
        other => RingStreamError::Transport {
            url: url.to_owned(),
            reason: other.to_string(),
        },
    }
}
