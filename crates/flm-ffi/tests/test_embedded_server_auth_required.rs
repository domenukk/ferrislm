// verification-level: V5
#![forbid(unsafe_code)]
//! Embedded app server must never run without bearer authentication (`L84.A.8`).
//!
//! - `build_embedded_serve_config` rejects an empty named-key set and never sets
//!   `insecure_no_auth`.
//! - `start_embedded_server` with no key specs fails loudly instead of binding an open server.
//! - With one generated named key on a loopback bind, `GET /v1/models` is `401` without a bearer
//!   token and `200` with the generated secret.
#![cfg(test)]

use std::path::PathBuf;

use flm_chat::ChatError;
use flm_ffi::{
    EmbeddedServerConfigDto, api::embedded_server::build_embedded_serve_config,
    generate_named_api_key, start_embedded_server, stop_embedded_server,
};
use flm_serve::NamedApiKey;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

/// Deterministic seed for the generated test key.
const KEY_SEED: u64 = 8_484;
/// Client name for the generated test key.
const CLIENT_NAME: &str = "auth-required-test";
/// Substring every "no key configured" error must carry.
const ERR_NEEDLE: &str = "named API key";
/// HTTP status line prefix for an unauthenticated request.
const STATUS_401: &str = "HTTP/1.1 401";
/// HTTP status line prefix for an authenticated request.
const STATUS_200: &str = "HTTP/1.1 200";

fn loopback_config(specs: Vec<String>) -> EmbeddedServerConfigDto {
    EmbeddedServerConfigDto {
        host: "127.0.0.1".to_owned(),
        port: 0,
        enable_unix_socket: false,
        unix_socket_path: None,
        unix_socket_trust_local_user: false,
        named_api_key_specs: specs,
        cors_origins: Vec::new(),
        model_id: Some("auth-test-model".to_owned()),
    }
}

/// Sends one raw HTTP/1.1 request to `addr` and returns the response status line.
async fn status_line_for(addr: &str, request: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    stream.write_all(request.as_bytes()).await?;
    stream.flush().await?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(chunk.get(..n).ok_or("short read slice")?);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    let status_line = text
        .lines()
        .next()
        .ok_or("server closed the connection without a status line")?;
    Ok(status_line.to_owned())
}

#[test]
fn test_build_embedded_serve_config_rejects_empty_key_set() -> Result<(), Box<dyn std::error::Error>>
{
    let cfg = loopback_config(Vec::new());
    let Err(err) = build_embedded_serve_config(&cfg, Vec::new(), None) else {
        return Err("empty named key set must be rejected".into());
    };
    match err {
        ChatError::InvalidArgument { reason } => {
            assert!(reason.contains(ERR_NEEDLE), "unexpected reason: {reason}");
        }
        other => return Err(format!("expected InvalidArgument, got {other:?}").into()),
    }

    let key = NamedApiKey::generate(CLIENT_NAME, KEY_SEED)?;
    let serve_cfg =
        build_embedded_serve_config(&cfg, vec![key], Some(PathBuf::from("/tmp/x.sock")))?;
    assert!(
        !serve_cfg.insecure_no_auth,
        "embedded ServeConfig must never disable auth"
    );
    assert_eq!(serve_cfg.named_api_keys.len(), 1);
    assert!(serve_cfg.has_api_key_auth());
    assert_eq!(
        serve_cfg.unix_socket_auth_policy,
        flm_serve::UnixSocketAuthPolicy::RequireBearerToken
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_embedded_server_requires_bearer_on_loopback() -> Result<(), Box<dyn std::error::Error>>
{
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_ffi_srv_auth_")
        .tempdir()?;
    flm_ffi::api::app::init_app(flm_ffi::api::dto::AppConfig {
        store_dir: temp_dir.path().display().to_string(),
        models_dir: None,
        max_conversations: Some(10),
        snapshot_interval_turns: Some(5),
        default_preset: None,
        max_turn_tokens: None,
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    // 1. No key specs at all: must fail loudly, never bind an open server.
    let no_key_err = match start_embedded_server(loopback_config(Vec::new())).await {
        Ok(status) => {
            let _stopped = stop_embedded_server()?;
            return Err(format!("server started without any key: {status:?}").into());
        }
        Err(err) => err,
    };
    assert!(
        no_key_err.to_string().contains(ERR_NEEDLE),
        "unexpected error: {no_key_err}"
    );

    // 2. One generated named key: bearer is required on the loopback TCP listener.
    let key_dto = generate_named_api_key(CLIENT_NAME.to_owned(), KEY_SEED)?;
    let status = start_embedded_server(loopback_config(vec![key_dto.spec.clone()])).await?;
    assert!(status.running);
    let base_url = status.tcp_base_url.ok_or("tcp base url missing")?;
    let addr = base_url
        .strip_prefix("http://")
        .ok_or("unexpected base url scheme")?
        .to_owned();

    let anon = status_line_for(
        &addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await?;
    let authed = status_line_for(
        &addr,
        &format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
            key_dto.secret
        ),
    )
    .await?;
    let stopped = stop_embedded_server()?;
    assert!(!stopped.running);

    assert!(
        anon.starts_with(STATUS_401),
        "request without bearer must be rejected, got: {anon}"
    );
    assert!(
        authed.starts_with(STATUS_200),
        "request with generated bearer must succeed, got: {authed}"
    );
    Ok(())
}
