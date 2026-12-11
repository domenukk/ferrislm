// verification-level: V5
//! Integration tests for `RemoteBackend` client and wasm32 compatibility.
//!
//! Enforces `docs/design/application_surface.md` §15.2, `docs/design/serve.md` §16.6, §16.7:
//! - Implements `crate::InferenceBackend`
//! - Implements `flm_agent::InferenceBackend`
//! - SSE event streaming with backpressure and cancellation
//! - Bearer token authentication and transport security validation
#![cfg(test)]

use std::{net::TcpStream, sync::Arc, time::Duration};

use flm_agent::InferenceBackend as AgentInferenceBackend;
use flm_serve::{
    InferenceBackend, ServeConfig, Server,
    api::dto::{ChatCompletionRequest, IncomingChatMessage},
    client::{RemoteBackend, RemoteClientError, RemoteConfig, RemoteTokenEvent},
};
use flm_testkit::MockBackend;
use futures::StreamExt;

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
const LOOPBACK_HOST: &str = "127.0.0.1";
const EPHEMERAL_BIND_ADDR: &str = "127.0.0.1:0";

struct TestHarness {
    server: Arc<Server>,
    pub port: u16,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TestHarness {
    fn start(
        backend: Arc<MockBackend>,
        config: ServeConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let backend_trait: Arc<dyn InferenceBackend> = backend;
        let config = ServeConfig {
            host: LOOPBACK_HOST.to_owned(),
            port: 0,
            ..config
        };
        let server = Server::bind(EPHEMERAL_BIND_ADDR, backend_trait, config)?;
        let port = server.local_addr()?.port();
        let server_arc = Arc::new(server);
        let s_clone = Arc::clone(&server_arc);

        let handle = std::thread::spawn(move || {
            s_clone
                .run_sync()
                .expect("mock server run_sync must succeed");
        });

        let mut connected = false;
        for _ in 0..50 {
            match TcpStream::connect((LOOPBACK_HOST, port)) {
                Ok(_stream) => {
                    connected = true;
                    break;
                }
                Err(err) => {
                    tracing::trace!(error = %err, "waiting for mock server to accept connections");
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !connected {
            return Err("Timed out waiting for server to accept connections".into());
        }

        Ok(Self {
            server: server_arc,
            port,
            handle: Some(handle),
        })
    }

    fn join(mut self) {
        self.server.shutdown();
        if let Some(h) = self.handle.take() {
            h.join().expect("mock server thread must not panic");
        }
    }
}

fn create_sample_chat_request(prompt: &str, stream: bool) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some("mock-model".to_owned()),
        messages: vec![IncomingChatMessage::user(prompt)],
        temperature: Some(0.7),
        top_p: Some(1.0),
        max_tokens: Some(32),
        stream: Some(stream),
        greedy: Some(false),
        ..Default::default()
    }
}

async fn verify_stream_chat_events(
    client: &RemoteBackend,
) -> Result<(), Box<dyn std::error::Error>> {
    let req = create_sample_chat_request("Hello streaming world", true);
    let mut stream = client.stream_chat_events(&req).await?;
    let mut received_content = false;
    let mut received_done = false;

    while let Some(event_res) = stream.next().await {
        let event = event_res?;
        match event {
            RemoteTokenEvent::Content(text) => {
                assert_ne!(text, "");
                received_content = true;
            }
            RemoteTokenEvent::Done { .. } => {
                received_done = true;
            }
            RemoteTokenEvent::Reasoning(_)
            | RemoteTokenEvent::ToolCall(_)
            | RemoteTokenEvent::Error(_) => {}
        }
    }

    assert!(received_content, "Expected to receive content tokens");
    assert!(received_done, "Expected to receive finish event");
    Ok(())
}

fn verify_sync_inference(client: &RemoteBackend) -> Result<(), Box<dyn std::error::Error>> {
    let mut tokens_seen = Vec::new();
    let gen_res = client.generate_stream(
        "Synchronous test prompt",
        None,
        Some(16),
        None,
        true,
        &mut |token_text, token_id| {
            tokens_seen.push((token_text.to_owned(), token_id));
            Ok(true)
        },
    )?;
    assert!(!gen_res.is_empty(), "Generated output must not be empty");
    assert!(!tokens_seen.is_empty(), "Callback must receive tokens");

    let encoded = client
        .encode("Test prompt for encode", false)
        .map_err(std::io::Error::other)?;
    assert_ne!(encoded.len(), 0);
    let decoded = client.decode(&encoded).map_err(std::io::Error::other)?;
    assert_ne!(decoded, "");
    Ok(())
}

async fn verify_agent_backend(client: &RemoteBackend) -> Result<(), Box<dyn std::error::Error>> {
    let agent_req = flm_agent::GenerateRequest {
        messages: vec![flm_agent::Message {
            id: flm_agent::types::MessageId::new("msg-1"),
            role: flm_agent::Role::User,
            content: vec![flm_agent::ContentPart::Text("Hello agent".to_owned())],
            meta: flm_agent::MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        max_tokens: Some(flm_agent::types::TokenCount::new(16)),
        priority: flm_agent::RunPriority::Interactive,
        mode: flm_agent::SessionExecutionMode::Standard,
        tools: Vec::new(),
        ..Default::default()
    };

    let mut agent_handle = AgentInferenceBackend::generate(client, agent_req)
        .await
        .map_err(std::io::Error::other)?;
    let mut agent_received_content = false;
    let mut agent_received_finish = false;

    while let Some(ev) = agent_handle.next_event().await {
        match ev {
            flm_agent::TokenEvent::Content(c) => {
                assert_ne!(c, "");
                agent_received_content = true;
            }
            flm_agent::TokenEvent::Finish => {
                agent_received_finish = true;
            }
            flm_agent::TokenEvent::Reasoning(_)
            | flm_agent::TokenEvent::Error(_)
            | flm_agent::TokenEvent::Queued { .. }
            | flm_agent::TokenEvent::Prefill { .. } => {}
        }
    }

    assert!(agent_received_content);
    assert!(agent_received_finish);
    Ok(())
}

#[tokio::test]
async fn test_remote_backend_streaming() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().await, ());
    let backend = Arc::new(MockBackend::new("mock-model"));
    let harness = TestHarness::start(backend, ServeConfig::default())?;

    let endpoint = format!("http://{LOOPBACK_HOST}:{}", harness.port);
    let config = RemoteConfig::builder(endpoint)
        .model_name("mock-model")
        .build()?;
    let client = RemoteBackend::new(config)?;

    verify_stream_chat_events(&client).await?;
    verify_sync_inference(&client)?;
    verify_agent_backend(&client).await?;

    harness.join();
    Ok(())
}

async fn verify_authorized_client(endpoint: &str) -> Result<(), Box<dyn std::error::Error>> {
    let auth_config = RemoteConfig::builder(endpoint)
        .model_name("mock-model")
        .api_key("secret-token-xyz")
        .build()?;
    let auth_client = RemoteBackend::new(auth_config)?;
    let req = create_sample_chat_request("Test authorized", false);
    let resp = auth_client.chat_completions(&req).await?;
    assert!(!resp.choices.is_empty());
    Ok(())
}

async fn verify_unauthorized_client(endpoint: &str) -> Result<(), Box<dyn std::error::Error>> {
    let unauth_config = RemoteConfig::builder(endpoint)
        .model_name("mock-model")
        .api_key("wrong-secret-token")
        .build()?;
    let unauth_client = RemoteBackend::new(unauth_config)?;
    let req = create_sample_chat_request("Test unauthorized", false);
    match unauth_client.chat_completions(&req).await {
        Err(RemoteClientError::HttpStatus { status, .. }) => {
            assert_eq!(status, 401);
            Ok(())
        }
        other => Err(format!("Expected HttpStatus 401, got: {other:?}").into()),
    }
}

fn verify_transport_security_checks() -> Result<(), Box<dyn std::error::Error>> {
    let insecure_url = "http://remote-server.internal:8080/v1";
    let refused_build = RemoteConfig::builder(insecure_url).build();
    match refused_build {
        Err(RemoteClientError::InsecureTransportRefused { .. }) => {}
        other => return Err(format!("Expected InsecureTransportRefused, got: {other:?}").into()),
    }

    let allowed_build = RemoteConfig::builder(insecure_url)
        .allow_insecure_transport(true)
        .build();
    let cfg = allowed_build?;
    assert!(cfg.allow_insecure_transport);
    Ok(())
}

#[tokio::test]
async fn test_remote_backend_auth_headers() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(*TEST_MUTEX.lock().await, ());
    let backend = Arc::new(MockBackend::new("mock-model"));
    let serve_cfg = ServeConfig {
        api_key: Some("secret-token-xyz".to_owned()),
        ..ServeConfig::default()
    };
    let harness = TestHarness::start(backend, serve_cfg)?;
    let endpoint = format!("http://{LOOPBACK_HOST}:{}", harness.port);

    verify_authorized_client(&endpoint).await?;
    verify_unauthorized_client(&endpoint).await?;
    verify_transport_security_checks()?;

    harness.join();
    Ok(())
}
