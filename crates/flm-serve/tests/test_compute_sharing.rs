// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end tests for on-device compute sharing across Unix Domain Sockets, Loopback TCP,
//! Multi-User Named Auth Keys (`NamedApiKey` / `ApiKeyRing`), per-user rate-limit isolation,
//! and `RemoteBackend` client reuse.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc, time::Duration};

use flm_serve::{
    ApiKeyRing, InferenceBackend, ListenEndpoint, NamedApiKey, PlatformComputeSharingSupport,
    ServeConfig, Server,
    api::dto::{ChatCompletionRequest, IncomingChatMessage},
    client::{RemoteBackend, RemoteClientError, RemoteConfig},
    resolve_safe_unix_socket_path, validate_unix_socket_path,
};
use flm_testkit::MockBackend;

fn create_chat_req(prompt: &str) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some("flm-shared-8b".to_owned()),
        messages: vec![IncomingChatMessage::user(prompt)],
        temperature: Some(0.0),
        top_p: Some(1.0),
        max_tokens: Some(16),
        stream: Some(false),
        greedy: Some(true),
        ..Default::default()
    }
}

#[test]
fn test_named_api_keys_and_platform_capabilities() {
    let caps = PlatformComputeSharingSupport::current();
    assert_ne!(caps.lifecycle_model, "");
    assert!(caps.tcp_loopback);
    assert_eq!(caps.unix_domain_socket, cfg!(unix));

    let zed_key = NamedApiKey::generate("zed-editor", 101).expect("generate zed key");
    let termux_key = NamedApiKey::generate("termux-cli", 202).expect("generate termux key");
    let cursor_key = NamedApiKey::generate("cursor-ide", 303).expect("generate cursor key");

    let ring = ApiKeyRing::from_config_sources(
        &[zed_key.clone(), termux_key.clone(), cursor_key.clone()],
        Some("legacy_raw_secret_token"),
    )
    .expect("build key ring");

    assert_eq!(ring.len(), 4);
    assert_eq!(
        ring.authenticate(&zed_key.secret).expect("zed auth").name(),
        "zed-editor"
    );
    assert_eq!(
        ring.authenticate(&termux_key.secret)
            .expect("termux auth")
            .name(),
        "termux-cli"
    );
    assert_eq!(
        ring.authenticate(&cursor_key.secret)
            .expect("cursor auth")
            .name(),
        "cursor-ide"
    );
    assert_eq!(
        ring.authenticate("legacy_raw_secret_token")
            .expect("legacy auth")
            .name(),
        "default"
    );
    assert!(ring.authenticate("flm_sk_wrong_secret_token").is_none());

    // Long macOS / iOS App Group path fallback check
    let long_ios_group_dir = PathBuf::from(
        "/private/var/mobile/Containers/Shared/AppGroup/8F9C2E1A-4B5D-4E6F-9A8B-1C2D3E4F5A6B/Library/Application Support/dev.ferrislm.shared/sockets",
    );
    let safe_sock = resolve_safe_unix_socket_path(&long_ios_group_dir);
    validate_unix_socket_path(&safe_sock).expect("safe socket path must fit sockaddr_un.sun_path");
}

#[tokio::test]
async fn test_dual_listener_unix_socket_and_tcp_with_remote_backend_reuse() {
    let unique_dir = std::env::temp_dir().join(format!("flm_uds_test_{}", std::process::id()));
    std::fs::create_dir_all(&unique_dir).expect("create temp dir");
    let sock_path = resolve_safe_unix_socket_path(&unique_dir);

    let alice_key = NamedApiKey::generate("alice-laptop", 1111).expect("generate alice key");
    let bob_key = NamedApiKey::generate("bob-phone", 2222).expect("generate bob key");

    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        named_api_keys: vec![alice_key.clone(), bob_key.clone()],
        unix_socket_path: if cfg!(unix) {
            Some(sock_path.clone())
        } else {
            None
        },
        unix_socket_auth_policy: flm_serve::UnixSocketAuthPolicy::RequireBearerToken,
        rate_limit_rpm: Some(2),
        rate_limit_burst: Some(2),
        cors_origins: vec!["http://localhost:3000".to_owned()],
        ..ServeConfig::default()
    };

    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new("flm-shared-8b"));
    let server = Arc::new(Server::bind("127.0.0.1:0", backend, config).expect("bind dual server"));

    let tcp_addr = server.local_addr().expect("local tcp addr");
    let endpoints = server.endpoints();
    assert_ne!(endpoints.len(), 0);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(server.unix_socket_path(), Some(sock_path.as_path()));
        let meta = std::fs::metadata(&sock_path).expect("socket file exists");
        assert_eq!(
            meta.permissions().mode() & 0o777,
            0o600,
            "Unix Domain Socket must have 0600 owner-only permissions"
        );
    }

    let srv_clone = Arc::clone(&server);
    let server_task = tokio::spawn(async move { srv_clone.run().await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    // 1. Connect RemoteBackend over TCP using Alice's NamedApiKey
    let tcp_endpoint = ListenEndpoint::Tcp {
        addr: tcp_addr,
        tls: false,
    };
    let alice_remote_cfg = RemoteConfig::from_endpoint(&tcp_endpoint)
        .named_api_key(alice_key.clone())
        .model_name("flm-shared-8b")
        .build()
        .expect("build alice tcp config");
    let alice_client = RemoteBackend::new(alice_remote_cfg).expect("create alice client");

    let req1 = create_chat_req("ping-from-alice-tcp");
    let resp1 = alice_client
        .chat_completions(&req1)
        .await
        .expect("alice TCP request 1");
    assert!(!resp1.choices.is_empty());

    // 2. Connect RemoteBackend over Unix Domain Socket using Bob's NamedApiKey (on Unix)
    #[cfg(unix)]
    {
        let unix_endpoint = ListenEndpoint::Unix(sock_path.clone());
        let bob_uds_cfg = RemoteConfig::from_endpoint(&unix_endpoint)
            .named_api_key(bob_key.clone())
            .model_name("flm-shared-8b")
            .build()
            .expect("build bob uds config");
        let bob_uds_client = RemoteBackend::new(bob_uds_cfg).expect("create bob uds client");

        let uds_req = create_chat_req("ping-from-bob-uds");
        let uds_resp = bob_uds_client
            .chat_completions(&uds_req)
            .await
            .expect("bob UDS request 1");
        assert!(!uds_resp.choices.is_empty());
    }

    // 3. Verify per-named-user rate limiting: Alice's 2nd request succeeds (2 RPM limit),
    // Alice's 3rd request hits 429, while Bob over TCP on the SAME IP still succeeds!
    let resp2 = alice_client
        .chat_completions(&req1)
        .await
        .expect("alice TCP request 2");
    assert!(!resp2.choices.is_empty());

    let alice_rate_limited = alice_client.chat_completions(&req1).await;
    match alice_rate_limited {
        Err(RemoteClientError::HttpStatus { status, .. }) => {
            assert_eq!(status, 429, "Alice's 3rd request must hit HTTP 429");
        }
        other => panic!("Expected HTTP 429 rate limit for Alice, got: {other:?}"),
    }

    let bob_tcp_cfg = RemoteConfig::from_endpoint(&tcp_endpoint)
        .named_api_key(bob_key)
        .model_name("flm-shared-8b")
        .build()
        .expect("build bob tcp config");
    let bob_tcp_client = RemoteBackend::new(bob_tcp_cfg).expect("create bob tcp client");
    let bob_tcp_req = create_chat_req("ping-from-bob-tcp");
    let bob_resp = bob_tcp_client
        .chat_completions(&bob_tcp_req)
        .await
        .expect("Bob must have his own rate-limit bucket distinct from Alice");
    assert!(!bob_resp.choices.is_empty());

    server.shutdown();
    let run_res = server_task.await.expect("join server task");
    assert!(run_res.is_ok());

    #[cfg(unix)]
    assert!(
        !sock_path.exists(),
        "Unix Domain Socket file must be unlinked upon server shutdown"
    );
    let _cleanup = std::fs::remove_dir_all(&unique_dir);
}
