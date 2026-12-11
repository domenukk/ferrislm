// verification-level: V5
//! CORS default-origin matrix (`L84.A.7`).
//!
//! Verifies `flm_serve::middleware::cors::cors_layer` semantics through real preflight requests:
//! - empty `cors_origins` (with or without any API key) allows ONLY the loopback origins,
//! - an explicit `*` without an API key allows any origin,
//! - an explicit `*` together with an API key (primary or named) is ignored.
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use flm_serve::{InferenceBackend, NamedApiKey, ServeConfig, Server};
use flm_testkit::MockBackend;

/// Serialises the server-spawning tests in this file (each binds an ephemeral port).
static TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Non-loopback attacker origin that must never be echoed back by default.
const EVIL_ORIGIN: &str = "https://evil.example";
/// Loopback origin present in the default allowlist (`names::ORIGIN_LOCALHOST`).
const LOOPBACK_ORIGIN: &str = "http://localhost";
/// Explicit non-loopback origin used for the allowlist case.
const EXPLICIT_ORIGIN: &str = "https://app.example.com";
/// Wildcard spec accepted by `ServeConfig::cors_origins` (`names::CORS_ALLOW_ALL`).
const WILDCARD: &str = "*";
/// Primary bearer key used for the "wildcard + key" cases.
const PRIMARY_KEY: &str = "cors-test-primary-key-0123456789";
/// Lower-cased response header emitted by `tower_http` for an allowed origin.
const HEADER_ALLOW_ORIGIN: &str = "access-control-allow-origin";
/// Bounded wait for the listener to come up.
const CONNECT_ATTEMPTS: usize = 50;
/// Sleep between connect attempts.
const CONNECT_RETRY_SLEEP: Duration = Duration::from_millis(10);
/// Socket read timeout for a single preflight exchange.
const READ_TIMEOUT: Duration = Duration::from_secs(5);

struct Harness {
    server: Arc<Server>,
    port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Harness {
    fn start(config: ServeConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("mock-model"));
        let config = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            ..config
        };
        let server = Arc::new(Server::bind("127.0.0.1:0", backend, config)?);
        let port = server.local_addr()?.port();
        let runner = Arc::clone(&server);
        let handle = std::thread::spawn(move || {
            if let Err(e) = runner.run_sync() {
                tracing::debug!("server thread exited: {e}");
            }
        });
        let mut connected = false;
        for _ in 0..CONNECT_ATTEMPTS {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(_probe) => {
                    connected = true;
                    break;
                }
                Err(err) => {
                    tracing::trace!("server not accepting connections yet: {err}");
                    std::thread::sleep(CONNECT_RETRY_SLEEP);
                }
            }
        }
        if !connected {
            return Err("timed out waiting for server to accept connections".into());
        }
        Ok(Self {
            server,
            port,
            handle: Some(handle),
        })
    }

    /// Sends a CORS preflight for `origin` and returns the value of
    /// `access-control-allow-origin` (lower-cased header name), if any.
    fn preflight_allow_origin(
        &self,
        origin: &str,
    ) -> Result<Option<String>, Box<dyn std::error::Error>> {
        let req = format!(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: {origin}\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: content-type,authorization\r\nConnection: close\r\n\r\n"
        );
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))?;
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        stream.write_all(req.as_bytes())?;
        stream.flush()?;
        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        let mut allow_origin = None;
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line)?;
            if read == 0 || line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case(HEADER_ALLOW_ORIGIN)
            {
                allow_origin = Some(value.trim().to_owned());
            }
        }
        Ok(allow_origin)
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take()
            && let Err(e) = h.join()
        {
            tracing::warn!("join server thread failed: {e:?}");
        }
    }
}

/// One row of the CORS matrix: server config → expected allow-origin for evil / loopback.
struct CorsCase {
    label: &'static str,
    config: ServeConfig,
    expect_evil: Option<&'static str>,
    expect_loopback: Option<&'static str>,
}

fn named_key() -> Result<NamedApiKey, Box<dyn std::error::Error>> {
    Ok(NamedApiKey::generate("cors-test-client", 42)?)
}

#[test]
fn test_cors_default_is_loopback_allowlist_not_wildcard() -> Result<(), Box<dyn std::error::Error>>
{
    let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
    let cases = vec![
        CorsCase {
            label: "no key + empty origins",
            config: ServeConfig::default(),
            expect_evil: None,
            expect_loopback: Some(LOOPBACK_ORIGIN),
        },
        CorsCase {
            label: "primary key + empty origins",
            config: ServeConfig {
                api_key: Some(PRIMARY_KEY.to_owned()),
                ..ServeConfig::default()
            },
            expect_evil: None,
            expect_loopback: Some(LOOPBACK_ORIGIN),
        },
        CorsCase {
            label: "named key only + empty origins (embedded-server shape)",
            config: ServeConfig {
                named_api_keys: vec![named_key()?],
                ..ServeConfig::default()
            },
            expect_evil: None,
            expect_loopback: Some(LOOPBACK_ORIGIN),
        },
        CorsCase {
            label: "explicit wildcard without key",
            config: ServeConfig {
                cors_origins: vec![WILDCARD.to_owned()],
                ..ServeConfig::default()
            },
            expect_evil: Some(WILDCARD),
            expect_loopback: Some(WILDCARD),
        },
        CorsCase {
            label: "explicit wildcard with primary key is ignored",
            config: ServeConfig {
                api_key: Some(PRIMARY_KEY.to_owned()),
                cors_origins: vec![WILDCARD.to_owned()],
                ..ServeConfig::default()
            },
            expect_evil: None,
            expect_loopback: Some(LOOPBACK_ORIGIN),
        },
        CorsCase {
            label: "explicit wildcard with named key is ignored",
            config: ServeConfig {
                named_api_keys: vec![named_key()?],
                cors_origins: vec![WILDCARD.to_owned()],
                ..ServeConfig::default()
            },
            expect_evil: None,
            expect_loopback: Some(LOOPBACK_ORIGIN),
        },
        CorsCase {
            label: "explicit origin list is used verbatim (loopback not implied)",
            config: ServeConfig {
                cors_origins: vec![EXPLICIT_ORIGIN.to_owned()],
                ..ServeConfig::default()
            },
            expect_evil: None,
            expect_loopback: None,
        },
    ];

    for case in cases {
        let harness = Harness::start(case.config)?;
        let evil = harness.preflight_allow_origin(EVIL_ORIGIN)?;
        assert_eq!(
            evil.as_deref(),
            case.expect_evil,
            "[{}] allow-origin for {EVIL_ORIGIN}",
            case.label
        );
        let loopback = harness.preflight_allow_origin(LOOPBACK_ORIGIN)?;
        assert_eq!(
            loopback.as_deref(),
            case.expect_loopback,
            "[{}] allow-origin for {LOOPBACK_ORIGIN}",
            case.label
        );
        if case.label.starts_with("explicit origin list") {
            let explicit = harness.preflight_allow_origin(EXPLICIT_ORIGIN)?;
            assert_eq!(
                explicit.as_deref(),
                Some(EXPLICIT_ORIGIN),
                "[{}] allow-origin for {EXPLICIT_ORIGIN}",
                case.label
            );
        }
    }
    Ok(())
}

#[test]
fn test_has_api_key_auth_counts_named_keys() -> Result<(), Box<dyn std::error::Error>> {
    assert!(!ServeConfig::default().has_api_key_auth());
    let primary = ServeConfig {
        api_key: Some(PRIMARY_KEY.to_owned()),
        ..ServeConfig::default()
    };
    assert!(primary.has_api_key_auth());
    let named = ServeConfig {
        named_api_keys: vec![named_key()?],
        ..ServeConfig::default()
    };
    assert!(named.has_api_key_auth());
    Ok(())
}
