// verification-level: V5
//! Integration tests for TLS transport, HTTPS socket serving, and Insecure Transport Refusal.
#![cfg(test)]

use std::{fs, path::PathBuf, sync::Arc, time::Duration};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use flm_serve::{
    InferenceBackend, ServeConfig, ServeOptions, Server,
    middleware::{extract_host_from_url, validate_transport_url},
};
use flm_testkit::MockBackend;
use rustls_pki_types::{CertificateDer, ServerName};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const TEST_CA_CERT_PEM: &str = "\
-----BEGIN CERTIFICATE-----\n\
MIIDFTCCAf2gAwIBAgIUQbjN7u75gSdbLCbaRXdWuI6qYKowDQYJKoZIhvcNAQEL\n\
BQAwEjEQMA4GA1UEAwwHVGVzdCBDQTAeFw0yNjA5MTUwMjUyMThaFw0zNjA5MTIw\n\
MjUyMThaMBIxEDAOBgNVBAMMB1Rlc3QgQ0EwggEiMA0GCSqGSIb3DQEBAQUAA4IB\n\
DwAwggEKAoIBAQC8FDLA3FIJXNRs+Qo4IkbVN9BkmcBDCBw3kxmKz3pu+meHODdG\n\
clSC0ehU7fRa4lDc7q0+B0k5lGoFthWMk1wKrHBcST87d9F/doh5SfU6vUkMjnzG\n\
oqdYLm2vIwM9t2SHgURPBJ7izZHZjoqB6SHnvO01KhPhL9YF4r7OUz6I5TOsy8S4\n\
uLyIxoAyPFtrq2YbTXvtKYostRm4TB6w/UDgZzCnGB9+3TOpWa+ZqQoB75E7sDjJ\n\
ykaPwvrrf2rQDkj77ugbflMQAZbCHPAFF7nHvmCJtb9HWlYqEErhMprt2CqyeTSg\n\
XHT/2f6Q+OEHBBSKAC4kIFD9bgO952iANmGvAgMBAAGjYzBhMB0GA1UdDgQWBBS6\n\
0xR43dt1QCbV842g6g/IIHdHGjAfBgNVHSMEGDAWgBS60xR43dt1QCbV842g6g/I\n\
IHdHGjAPBgNVHRMBAf8EBTADAQH/MA4GA1UdDwEB/wQEAwIBBjANBgkqhkiG9w0B\n\
AQsFAAOCAQEAT7ViQvNQbB6l6VQSKNVbgIFSbkoxBYKpbR4AA2raVJw29xV2TTwq\n\
Y5RA2vEhlE43ASHYbkX8LxEia4aQbYDgCLkJmSWGBNUjTHZQcHFICFx+YE6Ikybi\n\
CNnrVIRofXIiNjIihZ12X77K8jHwbYHf3gg63jqRGEr2z1wt3yQYZf3C4yaeIXpq\n\
nzuD1GMbufDxqtHFfHCE/aRHCqazn2/CbkT1aWxrGEr1RonkNbYbzaqCq0BMcQIG\n\
HngVy303stFTuWzW/Yl4ogS5HIB549n9w2OUsbxnBr3/7uDNo/3AtR7vsandcb76\n\
/vEGaGahwJMHlmlzdMUYM02bXtxZb9lVJg==\n\
-----END CERTIFICATE-----\n";

const TEST_SERVER_CERT_PEM: &str = "\
-----BEGIN CERTIFICATE-----\n\
MIIDRDCCAiygAwIBAgIUApCwkk0DRDNbNadTPbUziSy22KAwDQYJKoZIhvcNAQEL\n\
BQAwEjEQMA4GA1UEAwwHVGVzdCBDQTAeFw0yNjA5MTUwMjUyMThaFw0zNjA5MTIw\n\
MjUyMThaMBQxEjAQBgNVBAMMCWxvY2FsaG9zdDCCASIwDQYJKoZIhvcNAQEBBQAD\n\
ggEPADCCAQoCggEBAMtxDYiBXVHRHpUcGTiZc1iH5yqBBDajHTE110dLmYJSUUae\n\
3ZCsro8zmT1/fcWW9ZDcDIGqxCjhQ7Ms6YqQ489zHUYZksvuOwDDEegtgi0McNyW\n\
TOmFoPFsgRSb+RBZTyZqTgRYhRI2c5UzM6zzv+apuZBcs3VXLiDWxp7oOk/zUf/D\n\
OsYiaJ54owquf2ZpbFnIaInv8OunTI82YfaGlilg1drK/aL++wZFFYTvkvHY5/Bs\n\
dcl7tXmNVQyBbxdHnR5EHDA9IMnxGx0KfaWn7PN5bPCb7+wSSxHWbXJU3PoxTNQO\n\
zlIJ87SfVBXkDVr7eLQ9mMu6+2JnB1dDEIc/j3MCAwEAAaOBjzCBjDAMBgNVHRMB\n\
Af8EAjAAMAsGA1UdDwQEAwIFoDATBgNVHSUEDDAKBggrBgEFBQcDATAaBgNVHREE\n\
EzARgglsb2NhbGhvc3SHBH8AAAEwHQYDVR0OBBYEFJCuZJSOCT9MhxAsUcJDAHK2\n\
0IqWMB8GA1UdIwQYMBaAFLrTFHjd23VAJtXzjaDqD8ggd0caMA0GCSqGSIb3DQEB\n\
CwUAA4IBAQAt0Pn/6Ug0JPVan8e1Tl2w7q7ysM81nEoZJPXisps3brkBaSGwkmTV\n\
2wg5gnlWlRCcVLtcoh8By/a+SlhBT09KQn0A5CasKlqgd4uehkWjot5G6STv313m\n\
NNxnNnR9o3oEJ7oRRMvgJH4sAoAw1vkjBStOPypDyi2OKN9qR6CM8Co3ljU5bCv9\n\
3VXpDsn8UN666ymUt5fL5rxdH0tigg39WGsBkRJM1URze7TyjqzQZFEhZA/myt3b\n\
U05qNohRiFam/6knLJNl/pK8l1KyW3qBRRt+/w23PjJ4r2+9RWLeZOOLgGN/m7Z8\n\
YXfYtmlT6Mx9Gm9QBFKwwlmd1uUFpSd2\n\
-----END CERTIFICATE-----\n";

const TEST_SERVER_KEY_PEM: &str = "\
-----BEGIN PRIVATE KEY-----\n\
MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQDLcQ2IgV1R0R6V\n\
HBk4mXNYh+cqgQQ2ox0xNddHS5mCUlFGnt2QrK6PM5k9f33FlvWQ3AyBqsQo4UOz\n\
LOmKkOPPcx1GGZLL7jsAwxHoLYItDHDclkzphaDxbIEUm/kQWU8mak4EWIUSNnOV\n\
MzOs87/mqbmQXLN1Vy4g1sae6DpP81H/wzrGImieeKMKrn9maWxZyGiJ7/Drp0yP\n\
NmH2hpYpYNXayv2i/vsGRRWE75Lx2OfwbHXJe7V5jVUMgW8XR50eRBwwPSDJ8Rsd\n\
Cn2lp+zzeWzwm+/sEksR1m1yVNz6MUzUDs5SCfO0n1QV5A1a+3i0PZjLuvtiZwdX\n\
QxCHP49zAgMBAAECggEAFulH0Y8QHWi5qFKecdtbkXrXXoK3y2zEmt1/aHjBHwYk\n\
6m51xsH2dAt8PzVzyqQySlAd2x803DhnpsQba7mJjmazw0iaBFFzX6XtsazTs5MV\n\
Gs0/zYTObUyqSic5U3gGC+4o6csLoX4fDOHT+K8IIPK4V+O4v4bum6V/KjeTvvEV\n\
Fw3IHrltEarAZSABqDhOpg3J35u2AStJeMJ9m/tuAiR0bEy52ZsejomYYn7b6ogK\n\
u2IOk9ku5XoLR20hHhTRNrbDDuBeU/+VIlXCtbHykvb7YXYJXQUl8D1yeNudBHNf\n\
2486hxyqKD0xnoJzDwZEaNbmocS7hu2m7c22z1uV8QKBgQD/wqhAJgG15ELfSRD6\n\
5uLM2bYMTJQLmHvKQbS9W7mKKGmFlDXxUREyGIWwdlUmFYvPLPMPUUUyrHSUUQZ8\n\
VBPJSMfmO9/rgnkwIbgMSGTlFdn1p/FDrQEYB3KtzLBQTiM+HkcAZ3ejtwsDWLoQ\n\
9RWzQwmdUmDtUMsOGi4h1dPRdwKBgQDLodjly/xPGL65De6Vn/I7kjtKmCIN5jDC\n\
SKbb5k8vpuJSKzXd4Ge7gYBZ7nb2cXjfNMB7s0FmPnA/vq4l3qEQaRs3NzvkQ9Fp\n\
p60wecASuah+yJsg3h2nHlfoZzTYJRe8SesEtQW/QKMG3qT4t25hmlcr5P2P9xGh\n\
exOdvzBQ5QKBgCS2DS6ABhjUteCU/VH2WDGtQltLlqh/b61ddxMDGoPBPzxEROXp\n\
i/1T1cS5h4la6GGJgy38rWETrfwoETVBYEGxJ7hdecu1Q63r+R4SOiFD3LBNNe1P\n\
5OtNDmHyEpDEVnyxHeHp+BtQx8zoLHUIqN+9TKD/VRhbU3onud1zct8LAoGAWmx+\n\
Ulzop38HgklrfsnN2SIwbglsZduoHz3/ynpVA4YJzg8eFm7F4X+6LTU1Ym41DHjy\n\
WHvbOLnVQpk739kikJT73uMKF2z+Gvq4b2RBJI+JAPO33zqC1GknBC6AStL93UC9\n\
uhNgf/MF8dEAVOmvfGv69aTz6+/8xkZPCaeSnvkCgYBTr/R5q+ZzQYZ10HBHNd4V\n\
GzzV1Sz270ZWzxeu4G/zNgt+KdkARAitX6eD0Ll5lqwxhATzck+KlTQwBBLOClHK\n\
PC7Nl49+uuXFXjkPweGeb0PAVyg6f/8B5Z4JskGcZ93RtjP4cfg70W4TRx0pW4j+\n\
t/zqH5qjH5ddAjjSuEnBwQ==\n\
-----END PRIVATE KEY-----\n";

fn extract_cert_der_from_pem(pem: &str) -> CertificateDer<'static> {
    const START_TAG: &str = "-----BEGIN CERTIFICATE-----";
    const END_TAG: &str = "-----END CERTIFICATE-----";
    let Some(start_pos) = pem.find(START_TAG) else {
        return CertificateDer::from(Vec::new());
    };
    let start_idx = start_pos + START_TAG.len();
    let Some(end_idx) = pem.find(END_TAG) else {
        return CertificateDer::from(Vec::new());
    };
    let b64: String = pem[start_idx..end_idx]
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let bytes = match BASE64_STANDARD.decode(&b64) {
        Ok(b) => b,
        Err(err) => {
            tracing::trace!(error = %err, "Failed to decode certificate base64 payload");
            Vec::new()
        }
    };
    CertificateDer::from(bytes)
}

struct TlsTestHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
    cert_path: PathBuf,
    key_path: PathBuf,
}

impl TlsTestHarness {
    fn start(api_key: Option<String>) -> Result<Self, Box<dyn std::error::Error>> {
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let cert_path = tmp_dir.join(format!("flm_harness_cert_{pid}.pem"));
        let key_path = tmp_dir.join(format!("flm_harness_key_{pid}.pem"));

        fs::write(&cert_path, TEST_SERVER_CERT_PEM)?;
        fs::write(&key_path, TEST_SERVER_KEY_PEM)?;

        let backend = Arc::new(MockBackend::new("mock-model"));
        let backend_trait: Arc<dyn InferenceBackend> = backend;

        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            api_key,
            tls_cert: Some(cert_path.clone()),
            tls_key: Some(key_path.clone()),
            ..ServeConfig::default()
        };

        let server = Server::bind("127.0.0.1:0", backend_trait, config)?;
        assert!(server.is_tls(), "Server must have TLS enabled");
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            if let Err(e) = s_clone.run_sync() {
                tracing::debug!("TLS server thread exited: {e}");
            }
        });

        // Wait for socket to become available
        let mut connected = false;
        for _ in 0..50 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                connected = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for TLS server socket to listen".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
            cert_path,
            key_path,
        })
    }
}

impl Drop for TlsTestHarness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
        let remove_cert_res = fs::remove_file(&self.cert_path);
        if let Err(err) = remove_cert_res {
            tracing::trace!("failed to remove temp cert: {err}");
        }
        let remove_key_res = fs::remove_file(&self.key_path);
        if let Err(err) = remove_key_res {
            tracing::trace!("failed to remove temp key: {err}");
        }
    }
}

#[tokio::test]
async fn test_tls_server_e2e_https_handshake_and_endpoints()
-> Result<(), Box<dyn std::error::Error>> {
    let _test_lock = TEST_MUTEX.lock().await;

    let harness = TlsTestHarness::start(Some("tls-secret-key-999".to_owned()))?;
    let port = harness.port;

    // Build client with our test CA cert in root store
    let mut root_store = rustls::RootCertStore::empty();
    let cert_der = extract_cert_der_from_pem(TEST_CA_CERT_PEM);
    root_store.add(cert_der)?;

    let client_config = rustls::ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client_config));

    // 1. Request /health over HTTPS without auth -> 200 OK
    {
        let tcp_stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        let domain = ServerName::try_from("localhost")?.to_owned();
        let mut tls_stream = connector.connect(domain, tcp_stream).await?;

        let req = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        tls_stream.write_all(req.as_bytes()).await?;
        tls_stream.flush().await?;

        let mut response = String::new();
        tls_stream.read_to_string(&mut response).await?;
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "Expected 200 over TLS: {response}"
        );
        assert!(response.contains("\"ok\""));
    }

    // 2. Request /v1/models over HTTPS without auth -> 401 Unauthorized
    {
        let tcp_stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        let domain = ServerName::try_from("localhost")?.to_owned();
        let mut tls_stream = connector.connect(domain, tcp_stream).await?;

        let req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        tls_stream.write_all(req.as_bytes()).await?;
        tls_stream.flush().await?;

        let mut response = String::new();
        tls_stream.read_to_string(&mut response).await?;
        assert!(
            response.starts_with("HTTP/1.1 401 Unauthorized"),
            "Expected 401 over TLS: {response}"
        );
    }

    // 3. Request /v1/models over HTTPS with valid auth -> 200 OK
    {
        let tcp_stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        let domain = ServerName::try_from("localhost")?.to_owned();
        let mut tls_stream = connector.connect(domain, tcp_stream).await?;

        let req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tls-secret-key-999\r\nConnection: close\r\n\r\n";
        tls_stream.write_all(req.as_bytes()).await?;
        tls_stream.flush().await?;

        let mut response = String::new();
        tls_stream.read_to_string(&mut response).await?;
        assert!(
            response.starts_with("HTTP/1.1 200 OK"),
            "Expected 200 with auth over TLS: {response}"
        );
        assert!(response.contains("mock-model"));
    }

    Ok(())
}

#[tokio::test]
async fn test_tls_missing_or_corrupt_files_fail_loudly() {
    let _test_lock = TEST_MUTEX.lock().await;
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let corrupt_cert = tmp_dir.join(format!("flm_corrupt_cert_{pid}.pem"));
    let valid_key = tmp_dir.join(format!("flm_valid_key_{pid}.pem"));

    if let Err(err) = fs::write(&corrupt_cert, "not-a-real-pem-certificate") {
        tracing::trace!("failed to write corrupt cert: {err}");
    }
    if let Err(err) = fs::write(&valid_key, TEST_SERVER_KEY_PEM) {
        tracing::trace!("failed to write valid key: {err}");
    }

    let backend = Arc::new(MockBackend::new("mock-model"));
    let config = ServeConfig {
        tls_cert: Some(corrupt_cert.clone()),
        tls_key: Some(valid_key.clone()),
        ..ServeConfig::default()
    };

    let bind_res = Server::bind("127.0.0.1:0", backend, config);
    assert!(
        bind_res.is_err(),
        "Server::bind must fail loudly on corrupt TLS cert file"
    );

    let remove_cert_res = fs::remove_file(&corrupt_cert);
    if let Err(err) = remove_cert_res {
        tracing::trace!("failed to remove temp cert: {err}");
    }
    let remove_key_res = fs::remove_file(&valid_key);
    if let Err(err) = remove_key_res {
        tracing::trace!("failed to remove temp key: {err}");
    }
}

#[test]
fn test_transport_url_validation_matrix() {
    // 1. HTTPS and WSS schemes are always permitted
    assert!(validate_transport_url("https://api.openai.com/v1", false).is_ok());
    assert!(validate_transport_url("wss://stream.example.com/ws", false).is_ok());

    // 2. HTTP to loopback addresses is permitted without flag
    assert!(validate_transport_url("http://127.0.0.1:8080/v1", false).is_ok());
    assert!(validate_transport_url("http://localhost:3000/v1", false).is_ok());
    assert!(validate_transport_url("http://[::1]:8000/v1", false).is_ok());
    assert!(validate_transport_url("ws://localhost:8080/ws/v1/chat", false).is_ok());

    // 3. HTTP to non-loopback hosts is refused by default
    let res = validate_transport_url("http://192.168.1.100:8080/v1", false);
    assert!(
        res.is_err(),
        "Plaintext HTTP to 192.168.1.100 must be refused"
    );

    let res = validate_transport_url("http://api.remote-host.com/v1", false);
    assert!(
        res.is_err(),
        "Plaintext HTTP to remote host must be refused"
    );

    let res = validate_transport_url("ws://remote-service.com/ws", false);
    assert!(
        res.is_err(),
        "Plaintext WS to remote service must be refused"
    );

    // 4. Overriding with allow_insecure_transport allows non-loopback HTTP
    assert!(validate_transport_url("http://192.168.1.100:8080/v1", true).is_ok());
    assert!(validate_transport_url("http://api.remote-host.com/v1", true).is_ok());
    assert!(validate_transport_url("ws://remote-service.com/ws", true).is_ok());
}

#[test]
fn test_extract_host_from_url() {
    assert_eq!(
        extract_host_from_url("http://127.0.0.1:8080/v1/chat"),
        Some("127.0.0.1")
    );
    assert_eq!(
        extract_host_from_url("https://api.openai.com/v1"),
        Some("api.openai.com")
    );
    assert_eq!(extract_host_from_url("ws://[::1]:9090/ws"), Some("[::1]"));
    assert_eq!(extract_host_from_url("invalid-url"), None);
}

#[test]
fn test_tls_options_validation() {
    let tmp_dir = std::env::temp_dir();
    let cert_path = tmp_dir.join(format!("flm_test_cert_{}.pem", std::process::id()));
    let key_path = tmp_dir.join(format!("flm_test_key_{}.pem", std::process::id()));

    let write_cert_res = fs::write(
        &cert_path,
        "-----BEGIN CERTIFICATE-----\ntest\n-----END CERTIFICATE-----",
    );
    assert!(write_cert_res.is_ok());
    let write_key_res = fs::write(
        &key_path,
        "-----BEGIN PRIVATE KEY-----\ntest\n-----END PRIVATE KEY-----",
    );
    assert!(write_key_res.is_ok());

    // 1. Both files exist -> valid
    let opts = ServeOptions {
        tls_cert: Some(cert_path.clone()),
        tls_key: Some(key_path.clone()),
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_ok());

    // 2. Only cert provided -> error
    let opts = ServeOptions {
        tls_cert: Some(cert_path.clone()),
        tls_key: None,
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_err());

    // 3. Only key provided -> error
    let opts = ServeOptions {
        tls_cert: None,
        tls_key: Some(key_path.clone()),
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_err());

    // 4. Non-existent cert path -> error
    let opts = ServeOptions {
        tls_cert: Some(PathBuf::from("/nonexistent/path/cert.pem")),
        tls_key: Some(key_path.clone()),
        ..ServeOptions::default()
    };
    assert!(ServeConfig::from_options(opts).is_err());

    let remove_cert_res = fs::remove_file(cert_path);
    if let Err(err) = remove_cert_res {
        tracing::trace!("failed to remove temp cert: {err}");
    }
    let remove_key_res = fs::remove_file(key_path);
    if let Err(err) = remove_key_res {
        tracing::trace!("failed to remove temp key: {err}");
    }
}
