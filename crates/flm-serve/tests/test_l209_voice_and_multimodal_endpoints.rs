// verification-level: V5
//! Acceptance and Gate R test suite for `Track L209.B`:
//! 1. `POST /v1/audio/transcriptions` (routing, `OpenAI` STT aliases, fail-closed `422
//!    audio_input_not_supported`, Gemma-4 delimiters, `<think>`/`<|thought>` stripping).
//! 2. `POST /v1/messages` (Anthropic base64 & data-URI inline delimiters, non-stream + SSE).
//! 3. `POST /api/chat` (Ollama `images` inline lowering on non-stream + NDJSON stream + multi-model).
//! 4. `POST /v1/responses` (`input_image` string/object + `input_audio`, non-stream + SSE).
//! 5. `WS /ws/v1/chat` & `ServeAgentBackendAdapter::generate` (inline markers + `UserInput.attachments`).
//! 6. Real-checkpoint `--release` E2E on `models/gemma-4-e2b-it-4bit` (STT multipart + JSON) and
//!    `models/qwen3.5-0.8b` (Anthropic, Ollama, Responses, `ServeAgentBackendAdapter`, + fail-closed STT).

#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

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
use flm_chat::{AttachmentRef, ChatEvent, UserInput};
use flm_common::GenerationConfig;
use flm_engine::{
    Engine,
    device::{DevicePreference, select_compute_device},
};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, ModelCapabilitiesDto, MultiModelLoaderFn,
    MultiModelSwitcherBackend, RegisteredLocalModel, RuntimeBackend, ServeConfig,
    api::{
        anthropic::{
            AnthropicImageSource, AnthropicMessageContent, AnthropicMessageParam,
            AnthropicResponseContentBlock, ContentBlockParam, MessagesRequest, MessagesResponse,
        },
        dto::{ImageUrlPayload, IncomingChatMessage},
        flm_slash::ServeAgentBackendAdapter,
        multimodal_plan::MultimodalConfigTokens,
        ollama::dto::{OllamaChatRequest, OllamaChatResponse, OllamaOptions},
        responses::{
            ResponseImageUrl, ResponseInputContentPart, ResponseInputItem, ResponseItemContent,
            ResponsesInput, ResponsesRequest,
        },
    },
    backend::{
        ArchEvidence, ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor,
        StreamGenerationOptions, detect_chat_template_style,
    },
    build_router, names,
    router::RiffWavPcm16Header,
};
use flm_tokenizer::{MediaKind, MediaRef, MediaSource, PlanSegment, PromptPlan};
use futures::{SinkExt, StreamExt};
use image::{ImageFormat, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tower::ServiceExt;

fn repo_models_root() -> PathBuf {
    std::env::var_os("FLM_MODELS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"),
        PathBuf::from,
    )
}
const SPEECH_DISPATCHER_WAV: &str = "/usr/share/sounds/speech-dispatcher/dummy-message.wav";
const PATH_AUDIO_TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";
const PATH_ANTHROPIC_MESSAGES: &str = "/v1/messages";
const PATH_OLLAMA_CHAT: &str = "/api/chat";
const PATH_OPENAI_RESPONSES: &str = "/v1/responses";
const BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
const WAV_HEADER_LEN: usize = 44;
const SPEECH_SLICE_SAMPLES_16K_4_5S: usize = 72_000;

const QWEN35_VISION_START: u32 = 248_053;
const QWEN35_VISION_END: u32 = 248_054;
const QWEN35_IMAGE_PAD: u32 = 248_056;
const GEMMA4_BOA: u32 = 256_000;
const GEMMA4_EOA: u32 = 258_883;
const GEMMA4_AUDIO_PAD: u32 = 258_881;

#[derive(Debug)]
struct RecordingBackend {
    model_id: String,
    style: ChatTemplateStyle,
    config_tokens: Option<MultimodalConfigTokens>,
    reply: Mutex<String>,
    captured: Mutex<Vec<(String, PromptPlan)>>,
}

impl RecordingBackend {
    fn new(
        model_id: &str,
        style: ChatTemplateStyle,
        config_tokens: Option<MultimodalConfigTokens>,
        reply: &str,
    ) -> Self {
        Self {
            model_id: model_id.to_owned(),
            style,
            config_tokens,
            reply: Mutex::new(reply.to_owned()),
            captured: Mutex::new(Vec::new()),
        }
    }

    fn set_reply(&self, next: &str) {
        next.clone_into(&mut self.reply.lock().expect("reply lock"));
    }

    fn take_captured(&self) -> Vec<(String, PromptPlan)> {
        std::mem::take(&mut *self.captured.lock().expect("captured lock"))
    }
}

impl InferenceBackend for RecordingBackend {
    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn multimodal_config_tokens(&self) -> Option<MultimodalConfigTokens> {
        self.config_tokens.clone()
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(self.style)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = u32::try_from(prompt.split_whitespace().count().max(1))
            .map_err(|err| format!("mock prompt token count overflows u32: {err}"))?;
        Ok((10..10u32.saturating_add(count)).collect())
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.reply.lock().expect("reply lock").clone())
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
        let text = self.reply.lock().expect("reply lock").clone();
        let _keep = callback(&text, 1)?;
        Ok(text)
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        self.captured
            .lock()
            .expect("captured lock")
            .push((prompt.to_owned(), opts.prompt_plan.clone()));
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
        Some(8_192)
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }
}

fn qwen35_cfg() -> MultimodalConfigTokens {
    let mut cfg = MultimodalConfigTokens::default();
    cfg.model_type = Some("qwen3_5".to_owned());
    cfg.vision_start_token_id = Some(QWEN35_VISION_START);
    cfg.vision_end_token_id = Some(QWEN35_VISION_END);
    cfg.image_token_id = Some(QWEN35_IMAGE_PAD);
    cfg
}

fn gemma4_cfg() -> MultimodalConfigTokens {
    let mut cfg = MultimodalConfigTokens::default();
    cfg.model_type = Some("gemma4".to_owned());
    cfg.boa_token_id = Some(GEMMA4_BOA);
    cfg.eoa_token_id = Some(GEMMA4_EOA);
    cfg.audio_token_id = Some(GEMMA4_AUDIO_PAD);
    cfg
}

fn solid_png(red: u8, green: u8, blue: u8, width: u32, height: u32) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    RgbImage::from_pixel(width, height, Rgb([red, green, blue]))
        .write_to(&mut cursor, ImageFormat::Png)
        .expect("PNG");
    cursor.into_inner()
}

fn wav_pcm16_16khz(samples: &[i16]) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len().saturating_mul(2)).expect("wav u32");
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
    let mut wav = Vec::with_capacity(WAV_HEADER_LEN + samples.len() * 2);
    wav.extend_from_slice(bytemuck::bytes_of(&hdr));
    for &sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

async fn post_json<T: Serialize + Sync>(app: Router, uri: &str, body: &T) -> (StatusCode, Vec<u8>) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_vec(body).expect("ser JSON")))
        .expect("build POST");
    let resp = app.oneshot(req).await.expect("oneshot POST");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read POST");
    (status, bytes.to_vec())
}

#[derive(Serialize)]
struct SttJsonReq<'a> {
    model: &'a str,
    audio_base64: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt: Option<&'a str>,
}

#[derive(Deserialize)]
struct SttJsonResp {
    text: String,
    model: String,
}

#[derive(Deserialize)]
struct ErrEnvelope {
    error: ErrBody,
}

#[derive(Deserialize)]
struct ErrBody {
    code: Option<String>,
}

#[derive(Serialize)]
struct WsSendWire<'a> {
    r#type: &'static str,
    conversation: &'a str,
    input: UserInput,
}

#[derive(Deserialize)]
struct ResponsesResp {
    output_text: String,
}

async fn post_stt_json(
    app: Router,
    model: &str,
    b64: &str,
    prompt: Option<&str>,
) -> (StatusCode, Vec<u8>) {
    post_json(
        app,
        PATH_AUDIO_TRANSCRIPTIONS,
        &SttJsonReq {
            model,
            audio_base64: b64,
            prompt,
        },
    )
    .await
}

async fn post_multipart_wav(app: Router, model: &str, wav_bytes: &[u8]) -> (StatusCode, Vec<u8>) {
    let boundary = "----L209SttBoundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let req = Request::builder()
        .method("POST")
        .uri(PATH_AUDIO_TRANSCRIPTIONS)
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .expect("multipart req");
    let resp = app.oneshot(req).await.expect("multipart STT");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read mp");
    (status, bytes.to_vec())
}

async fn post_ollama_img(
    app: Router,
    model: &str,
    stream: bool,
    prompt: &str,
    b64: &str,
    greedy: bool,
) -> (StatusCode, Vec<u8>) {
    let mut msg = IncomingChatMessage::user(prompt);
    msg.images = Some(vec![b64.to_owned()]);
    let options = greedy.then(|| OllamaOptions {
        temperature: Some(0.0),
        num_predict: Some(24),
        seed: Some(42),
        ..OllamaOptions::default()
    });
    let req = OllamaChatRequest {
        model: Some(model.to_owned()),
        messages: vec![msg],
        stream: Some(stream),
        options,
        format: None,
        tools: None,
        think: None,
        keep_alive: None,
        lora: None,
    };
    post_json(app, PATH_OLLAMA_CHAT, &req).await
}

const QWEN35_DELIMS: ExpectedDelims = ExpectedDelims {
    start: QWEN35_VISION_START,
    placeholder: QWEN35_IMAGE_PAD,
    end: QWEN35_VISION_END,
};
const GEMMA4_DELIMS: ExpectedDelims = ExpectedDelims {
    start: GEMMA4_BOA,
    placeholder: GEMMA4_AUDIO_PAD,
    end: GEMMA4_EOA,
};

#[derive(Clone, Copy)]
struct ExpectedDelims {
    start: u32,
    placeholder: u32,
    end: u32,
}

fn assert_bracketed_media(
    plan: &PromptPlan,
    kind: MediaKind,
    delims: ExpectedDelims,
    expected_bytes: &[u8],
) {
    plan.validate().expect("PromptPlan::validate()");
    let idx = plan
        .segments()
        .iter()
        .position(|seg| matches!(seg, PlanSegment::Media { kind: k, .. } if *k == kind))
        .expect("PlanSegment::Media");
    assert!(idx > 0 && idx + 1 < plan.segments().len());
    let (PlanSegment::Text { ids: p }, PlanSegment::Text { ids: n }) =
        (&plan.segments()[idx - 1], &plan.segments()[idx + 1])
    else {
        panic!("Media segment must be bracketed by Text segments");
    };
    assert_eq!(
        plan.ids()[p.start as usize..p.end as usize].last().copied(),
        Some(delims.start)
    );
    assert_eq!(
        plan.ids()[n.start as usize..n.end as usize]
            .first()
            .copied(),
        Some(delims.end)
    );
    let slot = plan.media().iter().find(|s| s.kind == kind).expect("slot");
    assert_eq!(slot.placeholder_id, Some(delims.placeholder));
    match &slot.source {
        MediaSource::Bytes(raw) => assert_eq!(raw.as_slice(), expected_bytes),
        other => panic!("expected MediaSource::Bytes, got {other:?}"),
    }
}

fn make_two_model_router(a_id: &str, a_audio: bool, b_id: &str, b_audio: bool) -> Router {
    let reg = |id: &str, audio: bool| {
        let caps = ModelCapabilitiesDto {
            vision: true,
            audio,
            tools: true,
            thinking: true,
            ..ModelCapabilitiesDto::default()
        };
        RegisteredLocalModel::new(id, format!("/tmp/{id}"), caps)
    };
    let (p_cfg, p_style) = if a_audio {
        (gemma4_cfg(), ChatTemplateStyle::Gemma4)
    } else {
        (qwen35_cfg(), ChatTemplateStyle::ChatMl)
    };
    let primary_b: Arc<dyn InferenceBackend> = Arc::new(RecordingBackend::new(
        a_id,
        p_style,
        Some(p_cfg),
        &format!("routed-from:{a_id}"),
    ));
    let loader: MultiModelLoaderFn = Arc::new(|entry| {
        let cfg = if entry.capabilities.audio {
            gemma4_cfg()
        } else {
            qwen35_cfg()
        };
        Ok(Arc::new(RecordingBackend::new(
            &entry.model_id,
            ChatTemplateStyle::ChatMl,
            Some(cfg),
            &format!("routed-from:{}", entry.model_id),
        )))
    });
    let switcher = Arc::new(
        MultiModelSwitcherBackend::new(
            reg(a_id, a_audio),
            primary_b,
            vec![reg(b_id, b_audio)],
            2,
            loader,
        )
        .expect("switcher"),
    );
    build_router(Arc::new(AppState::new(switcher, ServeConfig::default())))
}

fn anthropic_img_req(
    model: &str,
    source: AnthropicImageSource,
    prompt: &str,
    stream: bool,
) -> MessagesRequest {
    MessagesRequest {
        model: Some(model.to_owned()),
        max_tokens: Some(24),
        system: None,
        messages: vec![AnthropicMessageParam {
            role: "user".to_owned(),
            content: AnthropicMessageContent::Blocks(vec![
                ContentBlockParam::Image { source },
                ContentBlockParam::Text {
                    text: prompt.to_owned(),
                },
            ]),
        }],
        tools: None,
        tool_choice: None,
        thinking: None,
        output_config: None,
        stream: Some(stream),
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: None,
        stop_sequences: None,
    }
}

fn empty_resp_part(kind: &str) -> ResponseInputContentPart {
    ResponseInputContentPart {
        r#type: kind.to_owned(),
        text: None,
        image_url: None,
        input_audio: None,
        data: None,
        format: None,
    }
}

fn responses_req(
    model: &str,
    stream: bool,
    media_part: ResponseInputContentPart,
    prompt: &str,
) -> ResponsesRequest {
    let mut text_part = empty_resp_part("input_text");
    text_part.text = Some(prompt.to_owned());
    ResponsesRequest {
        model: Some(model.to_owned()),
        input: ResponsesInput::Items(vec![ResponseInputItem {
            r#type: Some("message".to_owned()),
            role: Some("user".to_owned()),
            content: Some(ResponseItemContent::Parts(vec![media_part, text_part])),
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
        max_output_tokens: Some(24),
        max_tokens: None,
        temperature: Some(0.0),
        top_p: Some(1.0),
        stream: Some(stream),
        seed: Some(42),
        lora: None,
        previous_response_id: None,
    }
}

fn resp_img_part(image_url: ResponseImageUrl) -> ResponseInputContentPart {
    let mut p = empty_resp_part("input_image");
    p.image_url = Some(image_url);
    p
}

fn resp_audio_part(data: &str, format: &str) -> ResponseInputContentPart {
    let mut p = empty_resp_part("input_audio");
    p.data = Some(data.to_owned());
    p.format = Some(format.to_owned());
    p
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn recording_router(
    id: &str,
    style: ChatTemplateStyle,
    cfg: Option<MultimodalConfigTokens>,
    reply: &str,
) -> (Arc<RecordingBackend>, Router) {
    let b = Arc::new(RecordingBackend::new(id, style, cfg, reply));
    (
        b.clone(),
        build_router(Arc::new(AppState::new(b, ServeConfig::default()))),
    )
}

fn assert_qwen_img(plan: &PromptPlan, png: &[u8]) {
    assert_bracketed_media(plan, MediaKind::Image, QWEN35_DELIMS, png);
}

fn assert_gemma_audio(plan: &PromptPlan, wav: &[u8]) {
    assert_bracketed_media(plan, MediaKind::Audio, GEMMA4_DELIMS, wav);
}

fn assert_422_audio_unsupported(status: StatusCode, bytes: &[u8]) {
    assert_eq!(
        status,
        StatusCode::UNPROCESSABLE_ENTITY,
        "expected 422, got {status}: {}",
        String::from_utf8_lossy(bytes)
    );
    let env: ErrEnvelope = serde_json::from_slice(bytes).expect("parse 422 error");
    assert_eq!(env.error.code.as_deref(), Some("audio_input_not_supported"));
}

#[tokio::test]
async fn test_l209_audio_transcriptions_delimiters_aliases_routing_fail_closed_and_think_strip() {
    let samples: Vec<i16> = (0_i16..1600)
        .map(|i| (i % 61).saturating_mul(200))
        .collect();
    let wav_bytes = wav_pcm16_16khz(&samples);
    let wav_b64 = b64(&wav_bytes);
    let (audio_backend, app) = recording_router(
        "gemma-audio",
        ChatTemplateStyle::Gemma4,
        Some(gemma4_cfg()),
        "<think>listening carefully</think>\nSpeech dispatcher output module.",
    );

    let (st, bytes) = post_stt_json(
        app.clone(),
        "whisper-1",
        &wav_b64,
        Some("speech dispatcher"),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let parsed: SttJsonResp = serde_json::from_slice(&bytes).expect("parse STT");
    assert_eq!(
        (parsed.text.as_str(), parsed.model.as_str()),
        ("Speech dispatcher output module.", "whisper-1")
    );

    let captured = audio_backend.take_captured();
    assert_eq!(captured.len(), 1);
    assert!(captured[0].0.contains("<|turn>user") && captured[0].0.contains("<|turn>model"));
    assert!(!captured[0].0.contains("rms=") && !captured[0].0.contains("voiced_frames="));
    assert_gemma_audio(&captured[0].1, &wav_bytes);

    audio_backend.set_reply("<|thought>checking<thought|>Verbatim voice output.");
    let (mp_st, mp_bytes) = post_multipart_wav(app, "gpt-4o-transcribe", &wav_bytes).await;
    assert_eq!(mp_st, StatusCode::OK);
    let mp_parsed: SttJsonResp = serde_json::from_slice(&mp_bytes).expect("mp STT");
    assert_eq!(mp_parsed.text, "Verbatim voice output.");

    let multi_app = make_two_model_router("gemma-audio", true, "qwen-text-only", false);
    for alias in [
        "whisper-1",
        "gpt-4o-transcribe",
        "gpt-4o-mini-transcribe",
        "gemma-audio",
    ] {
        let (st_ok, ok_bytes) = post_stt_json(multi_app.clone(), alias, &wav_b64, None).await;
        assert_eq!(st_ok, StatusCode::OK, "alias '{alias}' failed");
        let resp: SttJsonResp = serde_json::from_slice(&ok_bytes).expect("alias STT");
        assert_eq!(resp.text, "routed-from:gemma-audio");
    }

    let (st_422, err_422) =
        post_stt_json(multi_app.clone(), "qwen-text-only", &wav_b64, None).await;
    assert_422_audio_unsupported(st_422, &err_422);
    assert_eq!(
        post_stt_json(multi_app, "nonexistent-stt-model", &wav_b64, None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );

    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 64,
        group_size: 64,
        vocab_size: 64,
    };
    let cfg = flm_engine::ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny cfg");
    let mut engine = Engine::with_dummy(
        Arc::new(flm_ops::CpuDevice::new()),
        &cfg,
        Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
    )
    .expect("tiny engine");
    let mut text_only_model = Arc::into_inner(engine.model).expect("unique model");
    text_only_model.audio_encoder = None;
    engine.model = Arc::new(text_only_model);
    assert!(!engine.model.has_audio());
    let rt = Arc::new(Runtime::new(Arc::new(engine), RuntimeOptions::default()).expect("rt"));
    let rt_app = build_router(Arc::new(AppState::from_runtime(rt, ServeConfig::default())));
    let (st_rt, rt_bytes) = post_stt_json(rt_app, "whisper-1", &wav_b64, None).await;
    assert_422_audio_unsupported(st_rt, &rt_bytes);
}

#[tokio::test]
async fn test_l209_anthropic_messages_inline_delimiters_and_streaming() {
    let png = solid_png(240, 20, 20, 16, 16);
    let png_b64 = b64(&png);
    let data_url = format!("data:image/png;base64,{png_b64}");
    let (backend, app) = recording_router(
        "qwen3.5-0.8b",
        ChatTemplateStyle::ChatMl,
        Some(qwen35_cfg()),
        "red",
    );

    let req1 = anthropic_base64_req("qwen3.5-0.8b", png_b64, "What color?", false);
    assert_eq!(
        post_json(app.clone(), PATH_ANTHROPIC_MESSAGES, &req1)
            .await
            .0,
        StatusCode::OK
    );

    let req2 = anthropic_img_req(
        "qwen3.5-0.8b",
        AnthropicImageSource {
            r#type: "url".to_owned(),
            media_type: None,
            data: None,
            url: Some(data_url),
        },
        "Color?",
        true,
    );
    let (st2, sse2) = post_json(app, PATH_ANTHROPIC_MESSAGES, &req2).await;
    assert_eq!(st2, StatusCode::OK);
    assert!(
        String::from_utf8(sse2)
            .expect("utf8")
            .contains("event: message_stop")
    );

    let captured = backend.take_captured();
    assert_eq!(captured.len(), 2);
    for (_, plan) in &captured {
        assert_qwen_img(plan, &png);
    }
}

#[tokio::test]
async fn test_l209_ollama_chat_images_stream_non_stream_and_multimodel() {
    let png = solid_png(20, 40, 240, 16, 16);
    let png_b64 = b64(&png);
    let (backend, app) = recording_router(
        "qwen3.5-0.8b",
        ChatTemplateStyle::ChatMl,
        Some(qwen35_cfg()),
        "blue",
    );

    for stream in [false, true] {
        let (st, bytes) = post_ollama_img(
            app.clone(),
            "qwen3.5-0.8b",
            stream,
            "Name color.",
            &png_b64,
            false,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        if stream {
            let combined: String = String::from_utf8(bytes)
                .expect("utf8")
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str::<OllamaChatResponse>(l).expect("ndjson"))
                .map(|c| c.message.content)
                .collect();
            assert_eq!(combined, "blue");
        } else {
            assert_eq!(
                serde_json::from_slice::<OllamaChatResponse>(&bytes)
                    .expect("ollama")
                    .message
                    .content,
                "blue"
            );
        }
    }

    let captured = backend.take_captured();
    assert_eq!(captured.len(), 2);
    for (_, plan) in &captured {
        assert_qwen_img(plan, &png);
    }

    let multi_app = make_two_model_router("model-a", false, "model-b", false);
    let (st_b, b_bytes) = post_ollama_img(multi_app, "model-b", false, "hi", &png_b64, false).await;
    assert_eq!(st_b, StatusCode::OK);
    let parsed_b: OllamaChatResponse = serde_json::from_slice(&b_bytes).expect("multi-b");
    assert_eq!(parsed_b.model, "model-b");
    assert_eq!(parsed_b.message.content, "routed-from:model-b");
}

#[tokio::test]
async fn test_l209_openai_responses_input_image_and_input_audio() {
    let png = solid_png(240, 20, 20, 16, 16);
    let data_url = format!("data:image/png;base64,{}", b64(&png));
    let (img_backend, img_app) = recording_router(
        "qwen3.5-0.8b",
        ChatTemplateStyle::ChatMl,
        Some(qwen35_cfg()),
        "red",
    );

    let (st1, bytes1) = post_json(
        img_app.clone(),
        PATH_OPENAI_RESPONSES,
        &responses_req(
            "qwen3.5-0.8b",
            false,
            resp_img_part(ResponseImageUrl::Url(data_url.clone())),
            "What color?",
        ),
    )
    .await;
    assert_eq!(st1, StatusCode::OK);
    assert_eq!(
        serde_json::from_slice::<ResponsesResp>(&bytes1)
            .expect("resp1")
            .output_text,
        "red"
    );

    let (st2, sse2) = post_json(
        img_app,
        PATH_OPENAI_RESPONSES,
        &responses_req(
            "qwen3.5-0.8b",
            true,
            resp_img_part(ResponseImageUrl::Object(ImageUrlPayload {
                url: data_url,
                detail: None,
            })),
            "Color?",
        ),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    assert!(
        String::from_utf8(sse2)
            .expect("utf8")
            .contains("response.completed")
    );

    let img_captured = img_backend.take_captured();
    assert_eq!(img_captured.len(), 2);
    for (_, plan) in &img_captured {
        assert_qwen_img(plan, &png);
    }

    let wav = wav_pcm16_16khz(&[100, -100, 200, -200, 300, -300]);
    let wav_b64 = b64(&wav);
    let (aud_backend, aud_app) = recording_router(
        "gemma-4",
        ChatTemplateStyle::Gemma4,
        Some(gemma4_cfg()),
        "heard audio",
    );
    let (st3, _) = post_json(
        aud_app,
        PATH_OPENAI_RESPONSES,
        &responses_req(
            "gemma-4",
            false,
            resp_audio_part(&wav_b64, "wav"),
            "Transcribe.",
        ),
    )
    .await;
    assert_eq!(st3, StatusCode::OK);
    let aud_captured = aud_backend.take_captured();
    assert_eq!(aud_captured.len(), 1);
    assert_gemma_audio(&aud_captured[0].1, &wav);
}

async fn run_agent_text(adapter: &ServeAgentBackendAdapter, user_text: String) -> String {
    let req = GenerateRequest {
        messages: vec![Message::new(AgentRole::User, user_text)],
        temperature: 0.0,
        max_tokens: Some(TokenCount::new(24)),
        enable_thinking: Some(false),
        ..GenerateRequest::default()
    };
    let mut handle = adapter.generate(req).await.expect("adapter generate");
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(text) => out.push_str(&text),
            TokenEvent::Finish => break,
            TokenEvent::Error(err) => panic!("ServeAgentBackendAdapter error: {err}"),
            _ => {}
        }
    }
    out
}

#[tokio::test]
async fn test_l209_ws_chat_and_serve_agent_adapter_inline_markers() {
    let png = solid_png(240, 20, 20, 16, 16);
    let png_hex = MediaRef::from_bytes(&png).to_hex();
    let wav = wav_pcm16_16khz(&[120, -120, 240, -240]);
    let wav_hex = MediaRef::from_bytes(&wav).to_hex();

    let backend = Arc::new(RecordingBackend::new(
        "qwen3.5-0.8b",
        ChatTemplateStyle::ChatMl,
        Some(qwen35_cfg()),
        "red",
    ));
    let adapter = ServeAgentBackendAdapter::new(backend.clone());
    let out = run_agent_text(
        &adapter,
        format!(
            "Look at [Image: red.png (image/png, sha256={png_hex})] and \
             <attachment name=\"clip.wav\" mime_type=\"audio/wav\" hash=\"{wav_hex}\" />"
        ),
    )
    .await;
    assert_eq!(out, "red");
    let _plain = run_agent_text(&adapter, "Plain text only".to_owned()).await;

    let adapter_captured = backend.take_captured();
    assert_eq!(adapter_captured.len(), 2);
    assert_eq!(adapter_captured[0].1.media().len(), 2);
    assert_qwen_img(&adapter_captured[0].1, &png);
    assert!(!adapter_captured[1].1.has_media());

    let ws_backend = Arc::new(RecordingBackend::new(
        "qwen3.5-0.8b",
        ChatTemplateStyle::ChatMl,
        Some(qwen35_cfg()),
        "ws-red",
    ));
    let cfg = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        insecure_no_auth: true,
        ..ServeConfig::default()
    };
    let router = build_router(Arc::new(AppState::new(ws_backend.clone(), cfg)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server_task = tokio::spawn(async move {
        let _res = axum::serve(listener, router).await;
    });

    let (mut ws_stream, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws/v1/chat"))
        .await
        .expect("connect WS");
    let frames = [
        WsSendWire {
            r#type: "send",
            conversation: "conv-l209",
            input: UserInput::text(format!(
                "What color is [Image: red.png (image/png, sha256={png_hex})]?"
            )),
        },
        WsSendWire {
            r#type: "send",
            conversation: "conv-l209-att",
            input: UserInput::with_attachments(
                "Inspect attached image",
                vec![AttachmentRef {
                    hash: png_hex,
                    name: "red.png".to_owned(),
                    mime_type: "image/png".to_owned(),
                    size_bytes: u64::try_from(png.len()).expect("PNG length fits in u64"),
                }],
            ),
        },
    ];
    for frame in &frames {
        ws_stream
            .send(WsMessage::Text(
                serde_json::to_string(frame).expect("ser ws").into(),
            ))
            .await
            .expect("send ws");
        while let Some(Ok(msg)) = ws_stream.next().await {
            if let WsMessage::Text(txt) = msg
                && let Ok(ChatEvent::Done { .. }) = serde_json::from_str::<ChatEvent>(&txt)
            {
                break;
            }
        }
    }
    let _close = ws_stream.close(None).await;
    server_task.abort();

    let ws_captured = ws_backend.take_captured();
    assert_eq!(ws_captured.len(), 2);
    for (_, plan) in &ws_captured {
        assert_qwen_img(plan, &png);
    }
}

fn build_real_state_and_backend(
    model_path: &Path,
    model_id: &str,
    spill_dir: PathBuf,
) -> (Arc<AppState>, Arc<dyn InferenceBackend>) {
    let dev = select_compute_device(DevicePreference::Cpu).expect("CPU");
    let model = flm_model::loader::load_model_from_dir(dev, model_path).expect("load model");
    let tok = flm_tokenizer::load_tokenizer_from_dir(model_path).expect("load tok");
    let engine =
        Arc::new(Engine::new(Arc::new(model), tok, GenerationConfig::default()).expect("engine"));
    let style = detect_chat_template_style(
        model_path,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(engine.model.spec().arch.as_str()),
        },
    )
    .unwrap_or(ChatTemplateStyle::ChatMl);
    let mut rt_opts = RuntimeOptions::concurrent();
    rt_opts.state_tiering.spill_dir = Some(spill_dir.clone());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), rt_opts).expect("runtime"));
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), model_id)
            .with_chat_template_style(style)
            .with_model_dir(model_path)
            .with_prefix_ring_dir(spill_dir),
    );
    let state =
        Arc::new(AppState::new(Arc::clone(&backend), ServeConfig::default()).with_runtime(runtime));
    (state, backend)
}

fn slice_first_4_5s_speech_wav() -> Option<Vec<u8>> {
    let raw = match std::fs::read(SPEECH_DISPATCHER_WAV) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::debug!(error = %err, "speech-dispatcher WAV unavailable");
            return None;
        }
    };
    let data_pos = raw
        .windows(4)
        .position(|w| w == b"data")
        .expect("data chunk");
    let pcm_slice = raw.get(data_pos.saturating_add(8)..).expect("PCM slice");
    let take_bytes = pcm_slice
        .len()
        .min(SPEECH_SLICE_SAMPLES_16K_4_5S.saturating_mul(2))
        & !1usize;
    let pcm16: Vec<i16> = pcm_slice[..take_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| i16::from_le_bytes(pair))
        .collect();
    Some(wav_pcm16_16khz(&pcm16))
}

fn anthropic_base64_req(
    model: &str,
    data_b64: String,
    prompt: &str,
    stream: bool,
) -> MessagesRequest {
    anthropic_img_req(
        model,
        AnthropicImageSource {
            r#type: "base64".to_owned(),
            media_type: Some("image/png".to_owned()),
            data: Some(data_b64),
            url: None,
        },
        prompt,
        stream,
    )
}

fn assert_stt_has_speech_dispatcher(label: &str, status: StatusCode, bytes: &[u8]) {
    assert_eq!(status, StatusCode::OK, "{label} failed");
    let txt = serde_json::from_slice::<SttJsonResp>(bytes)
        .expect("parse STT")
        .text;
    let lower = txt.to_ascii_lowercase();
    eprintln!("[L209-E2E] Gemma-4 STT {label} -> {txt:?}");
    assert!(
        lower.contains("speech dispatcher") || lower.contains("output module"),
        "Gemma-4 {label} STT mismatch: {txt:?}"
    );
}

#[tokio::test]
async fn test_l209_real_checkpoints_gemma4_stt_and_qwen35_all_protocols_e2e_release() {
    if cfg!(debug_assertions) {
        return;
    }

    let gemma_dir = repo_models_root().join("gemma-4-e2b-it-4bit");
    if gemma_dir.join("config.json").is_file()
        && let Some(wav_4_5s) = slice_first_4_5s_speech_wav()
    {
        let tmp = tempfile::tempdir().expect("gemma tmp");
        let (state, _) = build_real_state_and_backend(
            &gemma_dir,
            "gemma-4-e2b-it-4bit",
            tmp.path().to_path_buf(),
        );
        let app = build_router(state);
        let (mp_st, mp_bytes) = post_multipart_wav(app.clone(), "whisper-1", &wav_4_5s).await;
        assert_stt_has_speech_dispatcher("multipart", mp_st, &mp_bytes);
        let wav_b64 = b64(&wav_4_5s);
        let (st_json, json_bytes) = post_stt_json(app, "gemma-4-e2b-it-4bit", &wav_b64, None).await;
        assert_stt_has_speech_dispatcher("json", st_json, &json_bytes);
    }

    let qwen_dir = repo_models_root().join("qwen3.5-0.8b");
    if qwen_dir.join("config.json").is_file() {
        let tmp = tempfile::tempdir().expect("qwen tmp");
        let (state, backend) =
            build_real_state_and_backend(&qwen_dir, "qwen3.5-0.8b", tmp.path().to_path_buf());
        let app = build_router(state);

        let red_png = solid_png(240, 20, 20, 64, 64);
        let blue_png = solid_png(20, 40, 240, 64, 64);
        let (red_b64, blue_b64) = (b64(&red_png), b64(&blue_png));
        let (red_url, blue_url) = (
            format!("data:image/png;base64,{red_b64}"),
            format!("data:image/png;base64,{blue_b64}"),
        );
        let prompt = "What single solid color is this image? Answer in one word.";

        let dummy_wav_b64 = b64(&wav_pcm16_16khz(&[100, -100, 100, -100]));
        let (st_stt, stt_bytes) =
            post_stt_json(app.clone(), "whisper-1", &dummy_wav_b64, None).await;
        assert_422_audio_unsupported(st_stt, &stt_bytes);

        for (expected, img_b64, img_url) in
            [("red", &red_b64, &red_url), ("blue", &blue_b64, &blue_url)]
        {
            let anth_req = anthropic_base64_req("qwen3.5-0.8b", img_b64.clone(), prompt, false);
            let (st, bytes) = post_json(app.clone(), PATH_ANTHROPIC_MESSAGES, &anth_req).await;
            assert_eq!(st, StatusCode::OK);
            let anth_txt = serde_json::from_slice::<MessagesResponse>(&bytes)
                .expect("anthropic")
                .content
                .into_iter()
                .filter_map(|b| match b {
                    AnthropicResponseContentBlock::Text { text } => Some(text),
                    _ => None,
                })
                .collect::<String>()
                .to_ascii_lowercase();
            assert!(
                anth_txt.contains(expected),
                "Anthropic {expected}: {anth_txt:?}"
            );

            let (st_ol, ol_bytes) =
                post_ollama_img(app.clone(), "qwen3.5-0.8b", false, prompt, img_b64, true).await;
            assert_eq!(st_ol, StatusCode::OK);
            let ol_txt = serde_json::from_slice::<OllamaChatResponse>(&ol_bytes)
                .expect("ollama")
                .message
                .content
                .to_ascii_lowercase();
            assert!(ol_txt.contains(expected), "Ollama {expected}: {ol_txt:?}");

            let r_req = responses_req(
                "qwen3.5-0.8b",
                false,
                resp_img_part(ResponseImageUrl::Url(img_url.clone())),
                prompt,
            );
            let (st_r, r_bytes) = post_json(app.clone(), PATH_OPENAI_RESPONSES, &r_req).await;
            assert_eq!(st_r, StatusCode::OK);
            let r_txt = serde_json::from_slice::<ResponsesResp>(&r_bytes)
                .expect("responses")
                .output_text
                .to_ascii_lowercase();
            assert!(r_txt.contains(expected), "Responses {expected}: {r_txt:?}");
        }

        let red_ref = MediaRef::from_bytes(&red_png);
        let adapter = ServeAgentBackendAdapter::new(backend);
        let agent_out = run_agent_text(
            &adapter,
            format!(
                "[Image: red.png (image/png, sha256={})]\n{prompt}",
                red_ref.to_hex()
            ),
        )
        .await
        .to_ascii_lowercase();
        eprintln!("[L209-E2E] Qwen3.5 ServeAgentBackendAdapter (red) -> {agent_out:?}");
        assert!(agent_out.contains("red"), "adapter got: {agent_out:?}");
    }
}
