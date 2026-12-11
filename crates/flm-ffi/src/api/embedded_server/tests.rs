use flm_serve::backend::{
    ChatTemplateStyle, ModelDescriptor,
    axum::http::{HeaderValue, StatusCode, header},
};

use super::*;

#[test]
fn build_generate_request_forwards_explicit_session_id_and_defaults_when_absent() {
    let adapter = AppServeBackendAdapter::new(
        Arc::new(flm_chat::HeadlessNoopBackend::new()),
        "qwen3-4b".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: None,
        },
    );
    let overrides = flm_common::SamplingRequestOverrides::default();
    let req_with_sid = adapter.build_generate_request(
        "Hello world",
        None,
        &overrides,
        &[],
        None,
        Some("  session-custom-42  "),
    );
    assert_eq!(
        req_with_sid
            .session_id
            .as_ref()
            .map(flm_agent::SessionId::as_str),
        Some("session-custom-42")
    );

    let req_fallback_1 =
        adapter.build_generate_request("Hello world", None, &overrides, &[], None, Some("   "));
    let req_fallback_2 =
        adapter.build_generate_request("Hello world", None, &overrides, &[], None, None);
    let sid_1 = req_fallback_1
        .session_id
        .as_ref()
        .map(flm_agent::SessionId::as_str)
        .expect("fallback session id 1");
    let sid_2 = req_fallback_2
        .session_id
        .as_ref()
        .map(flm_agent::SessionId::as_str)
        .expect("fallback session id 2");
    assert!(sid_1.starts_with("embedded-srv-qwen3-4b-"));
    assert!(sid_2.starts_with("embedded-srv-qwen3-4b-"));
    assert_ne!(
        sid_1, sid_2,
        "headerless requests must not collide on one shared KV session"
    );
}

#[test]
fn resolve_embedded_unix_socket_path_respects_explicit_path_and_avoids_temp_dir_fallback() {
    crate::state::reset_app();
    let implicit_cfg = EmbeddedServerConfigDto {
        enable_unix_socket: true,
        unix_socket_path: None,
        ..EmbeddedServerConfigDto::default()
    };
    assert_eq!(resolve_embedded_unix_socket_path(&implicit_cfg), None);

    let explicit_cfg = EmbeddedServerConfigDto {
        enable_unix_socket: true,
        unix_socket_path: Some("/tmp/custom_flm_test.sock".to_owned()),
        ..EmbeddedServerConfigDto::default()
    };
    if cfg!(unix) {
        assert_eq!(
            resolve_embedded_unix_socket_path(&explicit_cfg),
            Some(PathBuf::from("/tmp/custom_flm_test.sock"))
        );
    }
}

#[derive(Debug)]
struct MockThinkStreamHandle(std::collections::VecDeque<flm_agent::TokenEvent>);
impl flm_agent::GenerationHandle for MockThinkStreamHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        let next = self.0.pop_front();
        Box::pin(async move { next })
    }
    fn abort(&mut self) {
        self.0.clear();
    }
}

#[derive(Debug)]
struct MockThinkBackend {
    caps: flm_agent::BackendCaps,
}
impl flm_agent::InferenceBackend for MockThinkBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }
    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        let events = std::collections::VecDeque::from(vec![
            flm_agent::TokenEvent::Reasoning("<think>step 1".to_owned()),
            flm_agent::TokenEvent::Content("final answer".to_owned()),
            flm_agent::TokenEvent::Finish,
        ]);
        let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(MockThinkStreamHandle(events));
        Box::pin(async move { Ok(handle) })
    }
}

#[test]
fn run_stream_with_request_emits_closing_think_tag_and_enforces_loopback_mcp_auth() {
    let mock_backend = Arc::new(MockThinkBackend {
        caps: flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: flm_agent::types::TokenCount::new(4096),
            execution_path: flm_agent::ExecutionPath::Mock,
        },
    });
    let adapter = AppServeBackendAdapter::new(
        mock_backend,
        "qwen3-4b".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: None,
        },
    );
    let mut chunks = Vec::new();
    let full = adapter
        .generate_stream("Hello", None, None, None, false, &mut |chunk, _tok_id| {
            chunks.push(chunk.to_owned());
            Ok(true)
        })
        .expect("generate_stream must succeed");
    assert_eq!(full, "<think>step 1</think>final answer");
    assert_eq!(chunks, vec!["<think>step 1", "</think>", "final answer"]);

    let named_key = NamedApiKey::generate("mcp-client", 99).expect("generate key");
    let empty_headers = axum::http::HeaderMap::new();
    assert_eq!(
        validate_loopback_mcp_bearer_token(&empty_headers, Some("flm_sk_test"), &[], false),
        Err(StatusCode::UNAUTHORIZED)
    );
    let mut valid_headers = axum::http::HeaderMap::new();
    valid_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {}", named_key.secret)).expect("header"),
    );
    assert_eq!(
        validate_loopback_mcp_bearer_token(&valid_headers, Some("flm_sk_other"), &[], false),
        Err(StatusCode::UNAUTHORIZED)
    );
    assert_eq!(
        validate_loopback_mcp_bearer_token(&valid_headers, None, &[named_key], false),
        Ok(())
    );
}
