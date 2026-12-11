// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for the FFI embedded on-device compute-sharing server controller.
#![cfg(test)]

use flm_ffi::{
    EmbeddedServerConfigDto, generate_named_api_key, get_embedded_server_status,
    get_platform_compute_sharing_support, start_embedded_server, stop_embedded_server,
};
#[cfg(unix)]
use flm_serve::api::dto::{ChatCompletionRequest, IncomingChatMessage};
use flm_serve::{
    ListenEndpoint, NamedApiKey,
    client::{RemoteBackend, RemoteConfig},
};

#[tokio::test]
async fn test_ffi_embedded_server_lifecycle_and_client_roundtrip() {
    let support = get_platform_compute_sharing_support().expect("query platform support");
    assert!(support.supports_tcp_loopback);
    assert_eq!(support.supports_unix_domain_socket, cfg!(unix));

    let key_dto = generate_named_api_key("vscode-extension".to_owned(), 4242)
        .expect("generate named api key");
    assert_eq!(key_dto.name, "vscode-extension");
    assert!(key_dto.secret.starts_with("flm_sk_"));
    assert!(key_dto.fingerprint.starts_with("flm_fp_"));

    let temp_dir = tempfile::Builder::new()
        .prefix("flm_ffi_srv_")
        .tempdir()
        .expect("create temp dir");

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
    .await
    .expect("init_app for embedded server test");

    let cfg = EmbeddedServerConfigDto {
        host: "127.0.0.1".to_owned(),
        port: 0,
        enable_unix_socket: cfg!(unix),
        unix_socket_path: Some(temp_dir.path().display().to_string()),
        unix_socket_trust_local_user: false,
        named_api_key_specs: vec![key_dto.spec.clone()],
        cors_origins: Vec::new(),
        model_id: Some("flm-mobile-8b".to_owned()),
    };

    let status = start_embedded_server(cfg)
        .await
        .expect("start embedded server");
    assert!(status.running);
    assert_eq!(status.model_id.as_deref(), Some("flm-mobile-8b"));
    assert_eq!(status.authorized_keys.len(), 1);
    assert_eq!(status.authorized_keys[0].name, "vscode-extension");
    assert_eq!(status.authorized_keys[0].fingerprint, key_dto.fingerprint);

    let queried = get_embedded_server_status().expect("get status");
    assert_eq!(queried, status);

    let tcp_url = status.tcp_base_url.expect("tcp base url");
    let tcp_ep = ListenEndpoint::parse(&tcp_url).expect("parse tcp url");
    let named_key = NamedApiKey::parse_spec(&key_dto.spec, 0).expect("parse named key");
    let remote_cfg = RemoteConfig::from_endpoint(&tcp_ep)
        .named_api_key(named_key.clone())
        .model_name("flm-mobile-8b")
        .build()
        .expect("build remote tcp config");
    let tcp_client = RemoteBackend::new(remote_cfg).expect("create tcp client");
    assert_eq!(tcp_client.model_name(), "flm-mobile-8b");

    #[cfg(unix)]
    {
        let uds_uri = status.unix_socket_uri.expect("unix socket uri");
        let uds_ep = ListenEndpoint::parse(&uds_uri).expect("parse uds uri");
        let uds_cfg = RemoteConfig::from_endpoint(&uds_ep)
            .named_api_key(named_key)
            .model_name("flm-mobile-8b")
            .build()
            .expect("build remote uds config");
        let uds_client = RemoteBackend::new(uds_cfg).expect("create uds client");
        let req = ChatCompletionRequest {
            model: Some("flm-mobile-8b".to_owned()),
            messages: vec![IncomingChatMessage::user("hello")],
            temperature: Some(0.0),
            top_p: Some(1.0),
            max_tokens: Some(8),
            stream: Some(false),
            greedy: Some(true),
            ..Default::default()
        };
        if let Err(err) = uds_client.chat_completions(&req).await {
            tracing::debug!(error = %err, "UDS embedded server response with unconfigured backend");
        }
    }

    #[cfg(not(unix))]
    {
        let fallback_cfg = RemoteConfig::from_endpoint(&tcp_ep)
            .named_api_key(named_key)
            .model_name("flm-mobile-8b")
            .build()
            .expect("build second remote tcp config");
        assert_eq!(fallback_cfg.model_name, "flm-mobile-8b");
    }

    let stopped = stop_embedded_server().expect("stop embedded server");
    assert!(!stopped.running);
    assert!(stopped.tcp_base_url.is_none());
}
