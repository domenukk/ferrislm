// verification-level: V5
//! Gate R regression suite for `Track L209.B` adversarial audit remediation:
//! - `P0-3` / `P2-7`: Split-token stop-sequence holdback (`"<|"` + `"im_end|>"`), prefix preservation
//!   (`"World<|im_end|>"`), and normal-EOF trailing partial flush across `ServeAgentBackendAdapter`,
//!   `POST /v1/responses` SSE, and `POST /api/chat` NDJSON.
//! - `P0-4`: Non-streaming Ollama `/api/chat` stopping on token 0 never leaks raw stop marker.
//! - `P0-5`: Anthropic `POST /v1/messages` (sync + SSE) reports `stop_reason: "end_turn"` and
//!   `stop_sequence: null` on internal `turn_close_marker`, reserving `"stop_sequence"` strictly
//!   for caller-requested stop sequences.
//! - `P0-6`: `POST /v1/audio/transcriptions` rejects missing/empty/malformed JSON, bad base64, and
//!   missing/empty multipart `file` parts loudly (`400`/`422`) instead of decoding headers as PCM16.
//! - `P1-4`: Anthropic `POST /v1/messages` routes registered models through `MultiModelSwitcherBackend`.
//! - `P1-5`: Audio STT checks `allowed_models` against the resolved hosted model ID for `OpenAI` aliases.
//! - `P2-3`, `P2-4`, `P2-5`: Span-0 `TEMPLATE_CONTINUATION` in `ServeAgentBackendAdapter`, strict
//!   base64 validation + short base64 support in Ollama `images`, and `422` rejection of unfetched
//!   `http(s)://` URLs in `/v1/responses` `input_image`.

#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::{Arc, Mutex};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use flm_agent::{
    GenerateRequest, InferenceBackend as AgentInferenceBackend, Message, Role as AgentRole,
    TokenCount, TokenEvent,
};
use flm_common::GenerationConfig;
use flm_serve::{
    AppState, InferenceBackend, ModelCapabilitiesDto, MultiModelLoaderFn,
    MultiModelSwitcherBackend, RegisteredLocalModel, ServeConfig,
    api::{
        anthropic::{
            AnthropicMessageContent, AnthropicMessageParam, AnthropicResponseContentBlock,
            MessagesRequest, MessagesResponse,
        },
        dto::IncomingChatMessage,
        flm_slash::ServeAgentBackendAdapter,
        multimodal_plan::MultimodalConfigTokens,
        ollama::dto::{OllamaChatRequest, OllamaChatResponse},
        responses::{
            ResponseImageUrl, ResponseInputContentPart, ResponseInputItem, ResponseItemContent,
            ResponsesInput, ResponsesRequest,
        },
    },
    auth_keys::{NamedApiKey, TokenQuotaPolicy},
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor, StreamGenerationOptions,
    },
    build_router, names,
    router::RiffWavPcm16Header,
};
use flm_tokenizer::{EncodeOptions, MediaRef, MediaSource, PromptPlan};
use serde::{Deserialize, Serialize};
use tower::ServiceExt;

const PATH_AUDIO_TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";
const PATH_ANTHROPIC_MESSAGES: &str = "/v1/messages";
const PATH_OLLAMA_CHAT: &str = "/api/chat";
const PATH_OPENAI_RESPONSES: &str = "/v1/responses";
const BODY_LIMIT_BYTES: usize = 4 * 1024 * 1024;
const QWEN35_VISION_START: u32 = 248_053;
const QWEN35_VISION_END: u32 = 248_054;
const QWEN35_IMAGE_PAD: u32 = 248_056;

#[derive(Debug)]
struct ScriptedTokenBackend {
    model_id: String,
    tokens: Mutex<Vec<String>>,
    config_tokens: Option<MultimodalConfigTokens>,
    encode_opts_seen: Mutex<Vec<EncodeOptions>>,
    plans_seen: Mutex<Vec<PromptPlan>>,
}

impl ScriptedTokenBackend {
    fn new(model_id: &str, tokens: &[&str]) -> Self {
        Self {
            model_id: model_id.to_owned(),
            tokens: Mutex::new(tokens.iter().map(|s| (*s).to_owned()).collect()),
            config_tokens: None,
            encode_opts_seen: Mutex::new(Vec::new()),
            plans_seen: Mutex::new(Vec::new()),
        }
    }

    fn with_qwen_tokens(mut self) -> Self {
        let mut cfg = MultimodalConfigTokens::default();
        cfg.model_type = Some("qwen3_5".to_owned());
        cfg.vision_start_token_id = Some(QWEN35_VISION_START);
        cfg.vision_end_token_id = Some(QWEN35_VISION_END);
        cfg.image_token_id = Some(QWEN35_IMAGE_PAD);
        self.config_tokens = Some(cfg);
        self
    }

    fn set_tokens(&self, tokens: &[&str]) {
        *self.tokens.lock().expect("tokens lock") =
            tokens.iter().map(|s| (*s).to_owned()).collect();
    }

    fn take_encode_opts(&self) -> Vec<EncodeOptions> {
        std::mem::take(&mut *self.encode_opts_seen.lock().expect("opts lock"))
    }

    fn take_plans(&self) -> Vec<PromptPlan> {
        std::mem::take(&mut *self.plans_seen.lock().expect("plans lock"))
    }
}

impl InferenceBackend for ScriptedTokenBackend {
    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn multimodal_config_tokens(&self) -> Option<MultimodalConfigTokens> {
        self.config_tokens.clone()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let n = u32::try_from(prompt.split_whitespace().count().max(1)).unwrap_or(1);
        Ok((10..10u32.saturating_add(n)).collect())
    }

    fn encode_with_options(
        &self,
        prompt: &str,
        options: EncodeOptions,
    ) -> Result<Vec<u32>, String> {
        self.encode_opts_seen
            .lock()
            .expect("opts lock")
            .push(options);
        self.encode(prompt, options.add_special)
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.tokens.lock().expect("tokens lock").concat())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let toks = self.tokens.lock().expect("tokens lock").clone();
        let mut full = String::new();
        for (idx, tok) in toks.iter().enumerate() {
            full.push_str(tok);
            let id = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
            if !callback(tok, id)? {
                break;
            }
        }
        Ok(full)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.plans_seen
            .lock()
            .expect("plans lock")
            .push(opts.prompt_plan.clone());
        self.generate_stream(
            prompt,
            opts.config,
            opts.max_tokens,
            opts.seed,
            opts.greedy,
            callback,
        )
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4_096)
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }
}

fn minimal_wav_16khz() -> Vec<u8> {
    let samples: [i16; 8] = [100, -100, 200, -200, 300, -300, 100, -100];
    let data_bytes = u32::try_from(samples.len() * 2).expect("wav u32");
    let hdr = RiffWavPcm16Header {
        riff_magic: *b"RIFF",
        riff_size_le: 36_u32.saturating_add(data_bytes).to_le(),
        wave_fmt_magic: *b"WAVEfmt ",
        fmt_chunk_size_le: 16_u32.to_le(),
        audio_format_le: 1_u16.to_le(),
        num_channels_le: 1_u16.to_le(),
        sample_rate_le: 16_000_u32.to_le(),
        byte_rate_le: 32_000_u32.to_le(),
        block_align_le: 2_u16.to_le(),
        bits_per_sample_le: 16_u16.to_le(),
        data_magic: *b"data",
        data_bytes_le: data_bytes.to_le(),
    };
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(bytemuck::bytes_of(&hdr));
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

async fn post_raw(
    app: Router,
    uri: &str,
    content_type: Option<&str>,
    auth_bearer: Option<&str>,
    body: Vec<u8>,
) -> (StatusCode, Vec<u8>) {
    let mut builder = Request::builder().method("POST").uri(uri);
    if let Some(ct) = content_type {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    if let Some(tok) = auth_bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let req = builder.body(Body::from(body)).expect("build req");
    let resp = app.oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read body");
    (status, bytes.to_vec())
}

async fn post_json<T: Serialize + Sync>(app: Router, uri: &str, body: &T) -> (StatusCode, Vec<u8>) {
    post_raw(
        app,
        uri,
        Some("application/json"),
        None,
        serde_json::to_vec(body).expect("ser JSON"),
    )
    .await
}

async fn run_adapter(backend: Arc<ScriptedTokenBackend>, user_text: &str) -> String {
    let adapter = ServeAgentBackendAdapter::new(backend);
    let req = GenerateRequest {
        messages: vec![Message::new(AgentRole::User, user_text.to_owned())],
        temperature: 0.0,
        max_tokens: Some(TokenCount::new(32)),
        enable_thinking: Some(false),
        ..GenerateRequest::default()
    };
    let mut handle = adapter.generate(req).await.expect("adapter generate");
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(t) => out.push_str(&t),
            TokenEvent::Finish => break,
            TokenEvent::Error(e) => panic!("adapter error: {e}"),
            _ => {}
        }
    }
    out
}

fn ollama_text_req(model: &str, stream: bool) -> OllamaChatRequest {
    OllamaChatRequest {
        model: Some(model.to_owned()),
        messages: vec![IncomingChatMessage::user("hi")],
        stream: Some(stream),
        options: None,
        format: None,
        tools: None,
        think: None,
        keep_alive: None,
        lora: None,
    }
}

fn responses_text_req(model: &str, stream: bool) -> ResponsesRequest {
    ResponsesRequest {
        model: Some(model.to_owned()),
        input: ResponsesInput::Text("hi".to_owned()),
        instructions: None,
        tools: None,
        tool_choice: None,
        reasoning: None,
        text: None,
        max_output_tokens: Some(32),
        max_tokens: None,
        temperature: Some(0.0),
        top_p: Some(1.0),
        stream: Some(stream),
        seed: None,
        lora: None,
        previous_response_id: None,
    }
}

fn collect_responses_sse_deltas(raw_sse: &[u8]) -> String {
    #[derive(Deserialize)]
    struct DeltaEvent {
        #[serde(default)]
        delta: Option<String>,
    }
    let text = String::from_utf8(raw_sse.to_vec()).expect("utf8 SSE");
    let mut acc = String::new();
    let mut expect_delta = false;
    for line in text.lines() {
        if let Some(ev) = line.strip_prefix("event: ") {
            expect_delta = ev.trim() == "response.output_text.delta";
        } else if expect_delta && let Some(data) = line.strip_prefix("data: ") {
            let parsed: DeltaEvent =
                serde_json::from_str(data).expect("valid response.output_text.delta SSE JSON");
            if let Some(d) = parsed.delta {
                acc.push_str(&d);
            }
            expect_delta = false;
        }
    }
    acc
}

fn collect_ollama_ndjson(raw: &[u8]) -> String {
    String::from_utf8(raw.to_vec())
        .expect("utf8 ndjson")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<OllamaChatResponse>(l).expect("ndjson chunk"))
        .map(|c| c.message.content)
        .collect()
}

#[tokio::test]
async fn test_l209_p0_3_split_token_stop_holdback_across_agent_responses_and_ollama_streams() {
    let backend = Arc::new(ScriptedTokenBackend::new("qwen-chatml", &[]));
    let app = build_router(Arc::new(AppState::new(
        backend.clone(),
        ServeConfig::default(),
    )));

    let cases: [(&str, &[&str], &str); 3] = [
        (
            "split_marker",
            &["Hello ", "<|", "im_end|>", "LEAKED"],
            "Hello ",
        ),
        ("prefix_in_stop_tok", &["World<|im_end|>TRAIL"], "World"),
        ("partial_prefix_eof", &["Check ", "<|"], "Check <|"),
    ];

    for (label, tokens, expected) in cases {
        backend.set_tokens(tokens);

        let agent_out = run_adapter(Arc::clone(&backend), "hi").await;
        assert_eq!(
            agent_out, expected,
            "ServeAgentBackendAdapter failed case '{label}'"
        );

        let (st_resp, sse_bytes) = post_json(
            app.clone(),
            PATH_OPENAI_RESPONSES,
            &responses_text_req("qwen-chatml", true),
        )
        .await;
        assert_eq!(st_resp, StatusCode::OK);
        assert_eq!(
            collect_responses_sse_deltas(&sse_bytes),
            expected,
            "/v1/responses SSE failed case '{label}'"
        );

        let (st_ol, ndjson_bytes) = post_json(
            app.clone(),
            PATH_OLLAMA_CHAT,
            &ollama_text_req("qwen-chatml", true),
        )
        .await;
        assert_eq!(st_ol, StatusCode::OK);
        assert_eq!(
            collect_ollama_ndjson(&ndjson_bytes),
            expected,
            "/api/chat NDJSON failed case '{label}'"
        );
    }
}

#[tokio::test]
async fn test_l209_p0_4_ollama_non_stream_first_token_stop_never_leaks_full_text() {
    let backend = Arc::new(ScriptedTokenBackend::new("qwen-chatml", &["<|im_end|>"]));
    let app = build_router(Arc::new(AppState::new(backend, ServeConfig::default())));

    let (st, bytes) = post_json(
        app,
        PATH_OLLAMA_CHAT,
        &ollama_text_req("qwen-chatml", false),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let parsed: OllamaChatResponse = serde_json::from_slice(&bytes).expect("parse ollama");
    assert_eq!(
        parsed.message.content, "",
        "first-token stop sequence must return empty string instead of leaking raw marker"
    );
}

fn anthropic_text_req(
    model: &str,
    stream: bool,
    stop_sequences: Option<Vec<String>>,
) -> MessagesRequest {
    MessagesRequest {
        model: Some(model.to_owned()),
        max_tokens: Some(32),
        system: None,
        messages: vec![AnthropicMessageParam {
            role: "user".to_owned(),
            content: AnthropicMessageContent::Text("say hi".to_owned()),
        }],
        tools: None,
        tool_choice: None,
        thinking: None,
        output_config: None,
        stream: Some(stream),
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: None,
        stop_sequences,
    }
}

#[tokio::test]
async fn test_l209_p0_5_anthropic_internal_turn_close_reports_end_turn_not_stop_sequence() {
    let backend = Arc::new(ScriptedTokenBackend::new(
        "qwen-chatml",
        &["Hi", "<|", "im_end|>", "ignored"],
    ));
    let app = build_router(Arc::new(AppState::new(
        backend.clone(),
        ServeConfig::default(),
    )));

    // 1. Internal turn_close_marker -> stop_reason = "end_turn", stop_sequence = None (sync + SSE).
    let (st_sync, sync_bytes) = post_json(
        app.clone(),
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("qwen-chatml", false, None),
    )
    .await;
    assert_eq!(st_sync, StatusCode::OK);
    let sync_resp: MessagesResponse = serde_json::from_slice(&sync_bytes).expect("sync anthropic");
    assert_eq!(sync_resp.stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(sync_resp.stop_sequence, None);
    assert_eq!(
        sync_resp.content,
        vec![AnthropicResponseContentBlock::Text {
            text: "Hi".to_owned()
        }]
    );

    let (st_sse, sse_bytes) = post_json(
        app.clone(),
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("qwen-chatml", true, None),
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    let sse_str = String::from_utf8(sse_bytes).expect("utf8 SSE");
    assert!(
        sse_str.contains("\"stop_reason\":\"end_turn\""),
        "SSE internal turn close must report end_turn: {sse_str}"
    );
    assert!(
        sse_str.contains("\"stop_sequence\":null"),
        "SSE internal turn close must report stop_sequence=null: {sse_str}"
    );

    // 2. Caller-requested stop sequence -> stop_reason = "stop_sequence", stop_sequence = Some("<END>").
    backend.set_tokens(&["Done", "<E", "ND>", "ignored"]);
    let user_stops = Some(vec!["<END>".to_owned()]);
    let (st_user, user_bytes) = post_json(
        app,
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("qwen-chatml", false, user_stops),
    )
    .await;
    assert_eq!(st_user, StatusCode::OK);
    let user_resp: MessagesResponse = serde_json::from_slice(&user_bytes).expect("user stop");
    assert_eq!(user_resp.stop_reason.as_deref(), Some("stop_sequence"));
    assert_eq!(user_resp.stop_sequence.as_deref(), Some("<END>"));
}

#[derive(Deserialize)]
struct ErrEnvelope {
    error: ErrBody,
}

#[derive(Deserialize)]
struct ErrBody {
    code: Option<String>,
}

#[tokio::test]
async fn test_l209_p0_6_audio_transcriptions_rejects_missing_and_malformed_payloads_loudly() {
    let backend = Arc::new(ScriptedTokenBackend::new("stt-mock", &["transcribed ok"]));
    let app = build_router(Arc::new(AppState::new(backend, ServeConfig::default())));

    // 1. JSON missing audio field -> 400.
    let (st_missing, _) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        None,
        br#"{"model":"whisper-1"}"#.to_vec(),
    )
    .await;
    assert_eq!(st_missing, StatusCode::BAD_REQUEST);

    // 2. JSON empty audio_base64 -> 400.
    let (st_empty, _) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        None,
        br#"{"model":"whisper-1","audio_base64":"   "}"#.to_vec(),
    )
    .await;
    assert_eq!(st_empty, StatusCode::BAD_REQUEST);

    // 3. Malformed JSON -> 400 (never decoded as raw PCM16).
    let (st_bad_json, _) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        None,
        b"{not valid json".to_vec(),
    )
    .await;
    assert_eq!(st_bad_json, StatusCode::BAD_REQUEST);

    // 4. Malformed base64 -> 422 invalid_audio_container (never falls back to ASCII bytes).
    let (st_bad_b64, bad_b64_bytes) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        None,
        br#"{"model":"whisper-1","audio_base64":"!!!not-valid-base64!!!"}"#.to_vec(),
    )
    .await;
    assert_eq!(st_bad_b64, StatusCode::UNPROCESSABLE_ENTITY);
    let bad_b64_err: ErrEnvelope = serde_json::from_slice(&bad_b64_bytes).expect("err json");
    assert_eq!(
        bad_b64_err.error.code.as_deref(),
        Some("invalid_audio_container")
    );

    // 5. Multipart missing file/audio part -> 400 (never decodes multipart headers as PCM16).
    let boundary = "----MissingFileBoundary";
    let mp_no_file = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--{boundary}--\r\n"
    );
    let (st_mp_missing, _) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some(&format!("multipart/form-data; boundary={boundary}")),
        None,
        mp_no_file.into_bytes(),
    )
    .await;
    assert_eq!(st_mp_missing, StatusCode::BAD_REQUEST);

    // 6. Raw audio/wav payload still succeeds -> 200.
    let (st_wav, _) = post_raw(
        app,
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("audio/wav"),
        None,
        minimal_wav_16khz(),
    )
    .await;
    assert_eq!(st_wav, StatusCode::OK);
}

#[tokio::test]
async fn test_l209_p1_4_anthropic_messages_multimodel_switcher_routing() {
    let reg = |id: &str| {
        RegisteredLocalModel::new(id, format!("/tmp/{id}"), ModelCapabilitiesDto::default())
    };
    let primary: Arc<dyn InferenceBackend> = Arc::new(ScriptedTokenBackend::new(
        "model-a",
        &["reply-from:model-a"],
    ));
    let loader: MultiModelLoaderFn = Arc::new(|entry| {
        Ok(Arc::new(ScriptedTokenBackend::new(
            &entry.model_id,
            &[&format!("reply-from:{}", entry.model_id)],
        )))
    });
    let switcher = Arc::new(
        MultiModelSwitcherBackend::new(reg("model-a"), primary, vec![reg("model-b")], 2, loader)
            .expect("switcher"),
    );
    let app = build_router(Arc::new(AppState::new(switcher, ServeConfig::default())));

    let (st_b, b_bytes) = post_json(
        app.clone(),
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("model-b", false, None),
    )
    .await;
    assert_eq!(st_b, StatusCode::OK);
    let parsed_b: MessagesResponse = serde_json::from_slice(&b_bytes).expect("parse B");
    assert_eq!(parsed_b.model, "model-b");
    assert_eq!(
        parsed_b.content,
        vec![AnthropicResponseContentBlock::Text {
            text: "reply-from:model-b".to_owned()
        }]
    );

    let (st_sse, sse_bytes) = post_json(
        app.clone(),
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("model-b", true, None),
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    assert!(
        String::from_utf8(sse_bytes)
            .expect("utf8")
            .contains("reply-from:model-b")
    );

    let (st_404, _) = post_json(
        app,
        PATH_ANTHROPIC_MESSAGES,
        &anthropic_text_req("unknown-model", false, None),
    )
    .await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_l209_p1_5_audio_stt_alias_quota_checked_against_resolved_hosted_model() {
    let backend = Arc::new(ScriptedTokenBackend::new("gemma-audio", &["hello"]));
    let allowed_key = NamedApiKey {
        name: "allowed-client".to_owned(),
        secret: "flm_secret_allowed_stt".to_owned(),
        quota: TokenQuotaPolicy {
            allowed_models: vec!["gemma-audio".to_owned()],
            allow_mcp: false,
            ..TokenQuotaPolicy::default()
        },
    };
    let denied_key = NamedApiKey {
        name: "denied-client".to_owned(),
        secret: "flm_secret_denied_stt".to_owned(),
        quota: TokenQuotaPolicy {
            allowed_models: vec!["other-model".to_owned()],
            allow_mcp: false,
            ..TokenQuotaPolicy::default()
        },
    };
    let cfg = ServeConfig {
        named_api_keys: vec![allowed_key, denied_key],
        insecure_no_auth: false,
        ..ServeConfig::default()
    };
    let app = build_router(Arc::new(AppState::new(backend, cfg)));
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(minimal_wav_16khz());
    let body = format!("{{\"model\":\"whisper-1\",\"audio_base64\":\"{wav_b64}\"}}").into_bytes();

    // Key allowing `gemma-audio` succeeds with `whisper-1` alias.
    let (st_ok, _) = post_raw(
        app.clone(),
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        Some("flm_secret_allowed_stt"),
        body.clone(),
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK);

    // Key allowing only `other-model` cannot bypass allowlist via `whisper-1` alias -> 403.
    let (st_403, _) = post_raw(
        app,
        PATH_AUDIO_TRANSCRIPTIONS,
        Some("application/json"),
        Some("flm_secret_denied_stt"),
        body,
    )
    .await;
    assert_eq!(st_403, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn test_l209_p2_3_p2_4_p2_5_agent_span0_options_ollama_b64_and_responses_remote_url() {
    // P2-3: ServeAgentBackendAdapter lowers multimodal prompts with TEMPLATE_CONTINUATION on span 0.
    let raw_img = vec![1_u8, 2, 3, 4];
    let img_ref = MediaRef::from_bytes(&raw_img);
    let backend = Arc::new(ScriptedTokenBackend::new("qwen3.5", &["ok"]).with_qwen_tokens());
    let _out = run_adapter(
        Arc::clone(&backend),
        format!(
            "[Image: tiny.png (image/png, sha256={})]\nDescribe",
            img_ref.to_hex()
        )
        .as_str(),
    )
    .await;
    let encode_opts = backend.take_encode_opts();
    assert!(
        !encode_opts.is_empty()
            && encode_opts
                .iter()
                .all(|o| !o.add_special && o.parse_special),
        "ServeAgentBackendAdapter multimodal lowering must use add_special=false, parse_special=true on all spans: {encode_opts:?}"
    );

    // P2-4: Ollama rejects invalid base64 in `images` loudly (400) AND accepts short valid base64 (<16 chars).
    let ol_backend = Arc::new(ScriptedTokenBackend::new("qwen3.5", &["ok"]).with_qwen_tokens());
    let ol_app = build_router(Arc::new(AppState::new(
        ol_backend.clone(),
        ServeConfig::default(),
    )));

    let mut bad_msg = IncomingChatMessage::user("look");
    bad_msg.images = Some(vec!["!!!not_base64!!!".to_owned()]);
    let (st_bad_ol, _) = post_json(
        ol_app.clone(),
        PATH_OLLAMA_CHAT,
        &OllamaChatRequest {
            model: Some("qwen3.5".to_owned()),
            messages: vec![bad_msg],
            stream: Some(false),
            options: None,
            format: None,
            tools: None,
            think: None,
            keep_alive: None,
            lora: None,
        },
    )
    .await;
    assert_eq!(st_bad_ol, StatusCode::BAD_REQUEST);

    let short_b64 = base64::engine::general_purpose::STANDARD.encode(&raw_img);
    assert!(short_b64.len() < 16);
    let mut short_msg = IncomingChatMessage::user("look");
    short_msg.images = Some(vec![short_b64]);
    let (st_short_ol, _) = post_json(
        ol_app,
        PATH_OLLAMA_CHAT,
        &OllamaChatRequest {
            model: Some("qwen3.5".to_owned()),
            messages: vec![short_msg],
            stream: Some(false),
            options: None,
            format: None,
            tools: None,
            think: None,
            keep_alive: None,
            lora: None,
        },
    )
    .await;
    assert_eq!(st_short_ol, StatusCode::OK);
    let plans = ol_backend.take_plans();
    assert_eq!(plans.len(), 1);
    match &plans[0].media()[0].source {
        MediaSource::Bytes(b) => assert_eq!(b.as_slice(), raw_img.as_slice()),
        other => panic!("expected MediaSource::Bytes for short base64, got {other:?}"),
    }

    // P2-5: OpenAI /v1/responses rejects unfetched http(s):// image URLs with 422.
    let resp_backend = Arc::new(ScriptedTokenBackend::new("qwen3.5", &["ok"]));
    let resp_app = build_router(Arc::new(AppState::new(
        resp_backend,
        ServeConfig::default(),
    )));
    let remote_req = ResponsesRequest {
        model: Some("qwen3.5".to_owned()),
        input: ResponsesInput::Items(vec![ResponseInputItem {
            r#type: Some("message".to_owned()),
            role: Some("user".to_owned()),
            content: Some(ResponseItemContent::Parts(vec![ResponseInputContentPart {
                r#type: "input_image".to_owned(),
                text: None,
                image_url: Some(ResponseImageUrl::Url(
                    "https://example.com/cat.png".to_owned(),
                )),
                input_audio: None,
                data: None,
                format: None,
            }])),
            reasoning: None,
            summary: None,
            call_id: None,
            name: None,
            arguments: None,
            output: None,
        }]),
        instructions: None,
        tools: None,
        tool_choice: None,
        reasoning: None,
        text: None,
        max_output_tokens: Some(16),
        max_tokens: None,
        temperature: Some(0.0),
        top_p: Some(1.0),
        stream: Some(false),
        seed: None,
        lora: None,
        previous_response_id: None,
    };
    let (st_remote, remote_bytes) = post_json(resp_app, PATH_OPENAI_RESPONSES, &remote_req).await;
    assert_eq!(st_remote, StatusCode::UNPROCESSABLE_ENTITY);
    let remote_err: ErrEnvelope = serde_json::from_slice(&remote_bytes).expect("remote err");
    assert_eq!(
        remote_err.error.code.as_deref(),
        Some("remote_media_url_unsupported")
    );
}
