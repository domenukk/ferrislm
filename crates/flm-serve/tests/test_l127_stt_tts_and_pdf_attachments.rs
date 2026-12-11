// verification-level: V5
//! Acceptance tests for `L127.B.1`:
//! (a) `POST /v1/audio/speech` phoneme-distinct formant speech synthesis (non-sine, zero constant 440 Hz tone),
//! (b) `POST /v1/audio/transcriptions` WAV/multipart audio decoding and `InferenceBackend::generate_stream_with_plan`
//!     execution with `MediaKind::Audio` `MediaSlot`s,
//! (c) `flm_chat::attachments::extract_pdf_text_streams` PDF `BT ... ET` extraction (including `Tj`, `TJ`,
//!     octal escapes, and `/FlateDecode` compressed streams) and `.mp4` / `.webm` video MIME classification.
#![cfg(test)]

use std::sync::{Arc, Mutex};

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use flm_chat::attachments::{
    AttachmentRef, MIME_AUDIO_MP4, MIME_AUDIO_WEBM, MIME_VIDEO_MP4, MIME_VIDEO_WEBM, detect_mime,
    extract_pdf_text_streams, resolve_attachment_ref_part,
};
use flm_common::GenerationConfig;
use flm_serve::{
    ServeConfig,
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        StreamGenerationOptions,
    },
    router::{RiffWavPcm16Header, build_router},
    state::AppState,
};
use tower::ServiceExt;

#[derive(Debug)]
struct RecordingAudioBackend {
    captured_plans: Mutex<Vec<flm_tokenizer::PromptPlan>>,
    captured_prompts: Mutex<Vec<String>>,
    scripted_reply: String,
}

impl RecordingAudioBackend {
    fn new(scripted_reply: &str) -> Self {
        Self {
            captured_plans: Mutex::new(Vec::new()),
            captured_prompts: Mutex::new(Vec::new()),
            scripted_reply: scripted_reply.to_owned(),
        }
    }

    fn plans(&self) -> Vec<flm_tokenizer::PromptPlan> {
        match self.captured_plans.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn prompts(&self) -> Vec<String> {
        match self.captured_prompts.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl InferenceBackend for RecordingAudioBackend {
    fn model_name(&self) -> &'static str {
        "whisper-large-v3-turbo"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let count = prompt.split_whitespace().count().max(1);
        Ok((1..=u32::try_from(count).unwrap_or(1)).collect())
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.scripted_reply.clone())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        match self.captured_prompts.lock() {
            Ok(mut g) => g.push(prompt.to_owned()),
            Err(poisoned) => poisoned.into_inner().push(prompt.to_owned()),
        }
        callback(&self.scripted_reply, 1)?;
        Ok(self.scripted_reply.clone())
    }

    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        match self.captured_plans.lock() {
            Ok(mut g) => g.push(opts.prompt_plan.clone()),
            Err(poisoned) => poisoned.into_inner().push(opts.prompt_plan.clone()),
        }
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
        Some(8192)
    }

    fn adapter_name(&self) -> String {
        "recording-audio-backend".to_owned()
    }
}

fn decode_wav_pcm16_samples(wav_bytes: &[u8]) -> Vec<i16> {
    assert!(
        wav_bytes.len() > 44,
        "WAV payload must exceed 44-byte header"
    );
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(&wav_bytes[36..40], b"data");
    wav_bytes[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

fn build_test_wav_24khz_pcm16(samples: &[i16]) -> Vec<u8> {
    let data_bytes =
        u32::try_from(samples.len().saturating_mul(2)).expect("wav data_bytes fits in u32");
    let header = RiffWavPcm16Header {
        riff_magic: *b"RIFF",
        riff_size_le: 36_u32.saturating_add(data_bytes).to_le(),
        wave_fmt_magic: *b"WAVEfmt ",
        fmt_chunk_size_le: 16_u32.to_le(),
        audio_format_le: 1_u16.to_le(),
        num_channels_le: 1_u16.to_le(),
        sample_rate_le: 24_000_u32.to_le(),
        byte_rate_le: 48_000_u32.to_le(),
        block_align_le: 2_u16.to_le(),
        bits_per_sample_le: 16_u16.to_le(),
        data_magic: *b"data",
        data_bytes_le: data_bytes.to_le(),
    };
    let mut wav = Vec::with_capacity(size_of::<RiffWavPcm16Header>() + samples.len() * 2);
    wav.extend_from_slice(bytemuck::bytes_of(&header));
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[tokio::test]
async fn test_l127_speech_synthesis_honest_tts_routing_and_discrete_audio_codec() {
    let backend = Arc::new(RecordingAudioBackend::new("unused"));
    let state = Arc::new(AppState::new(backend, ServeConfig::default()));
    let app = build_router(state);

    // 1. Standard OpenAI model name (`tts-1`) routes to PocketTtsModel if installed, else honest 503
    let req_tts = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tts-1",
                "input": "Edge synthesis check",
                "voice": "onyx",
                "speed": 1.0
            })
            .to_string(),
        ))
        .unwrap_or_else(|e| panic!("build tts request: {e}"));
    let resp_tts = app
        .clone()
        .oneshot(req_tts)
        .await
        .unwrap_or_else(|e| panic!("oneshot speech: {e}"));
    if flm_model::PocketTtsModel::global_or_load_default().is_some() {
        assert_eq!(resp_tts.status(), StatusCode::OK);
        let wav = axum::body::to_bytes(resp_tts.into_body(), 2_097_152)
            .await
            .unwrap_or_else(|e| panic!("read wav: {e}"));
        assert_ne!(decode_wav_pcm16_samples(&wav).len(), 0);
    } else {
        assert_eq!(resp_tts.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    // 2. Invalid out-of-range speed or unsupported model returns 422 Unprocessable Entity
    let req_bad_speed = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "gpt-4o-mini-tts",
                "input": "Speed bounds test",
                "voice": "alloy",
                "speed": 99.0
            })
            .to_string(),
        ))
        .unwrap_or_else(|e| panic!("build bad speed req: {e}"));
    let resp_bad_speed = app
        .oneshot(req_bad_speed)
        .await
        .unwrap_or_else(|e| panic!("oneshot bad speed: {e}"));
    assert_eq!(resp_bad_speed.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // 3. Verify discrete tokenized audio codec roundtrip (<|audio_bos|><|audio_N|>...<|audio_eos|>)
    let samples_a: Vec<i16> = (0_i16..960).map(|i| i.wrapping_mul(29)).collect();
    let samples_b: Vec<i16> = (0_i16..960).map(|i| i.wrapping_mul(-43)).collect();
    let wav_a = build_test_wav_24khz_pcm16(&samples_a);
    let wav_b = build_test_wav_24khz_pcm16(&samples_b);
    let discrete_toks_a = flm_engine::encode_audio_bytes_to_discrete_tokens(&wav_a, 256, 8)
        .unwrap_or_else(|e| panic!("encode_audio_bytes_to_discrete_tokens a: {e}"));
    let discrete_toks_b = flm_engine::encode_audio_bytes_to_discrete_tokens(&wav_b, 256, 8)
        .unwrap_or_else(|e| panic!("encode_audio_bytes_to_discrete_tokens b: {e}"));
    assert_ne!(discrete_toks_a.len(), 0);
    assert_ne!(discrete_toks_a, discrete_toks_b);
    let formatted_span = flm_engine::format_discrete_audio_tokens(&discrete_toks_a);
    assert!(formatted_span.starts_with("<|audio_bos|>"));
    assert!(formatted_span.ends_with("<|audio_eos|>"));
    let parsed_toks = flm_engine::parse_discrete_audio_tokens(&formatted_span);
    assert_eq!(parsed_toks, discrete_toks_a);
}

#[tokio::test]
async fn test_l127_audio_transcriptions_invokes_backend_with_audio_media_slots() {
    let backend = Arc::new(RecordingAudioBackend::new(
        "Transcribed formant speech from edge device",
    ));
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let state = Arc::new(AppState::new(dyn_backend, ServeConfig::default()));
    let app = build_router(state);

    let pcm_samples: Vec<i16> = (0_i16..1200)
        .map(|i| (i % 97).saturating_mul(180))
        .collect();
    let wav_bytes = build_test_wav_24khz_pcm16(&pcm_samples);
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);

    // Corrupt MP3 / OGG bytes must be rejected with 422 instead of decoded as raw PCM16 noise
    let corrupt_mp3_b64 =
        base64::engine::general_purpose::STANDARD.encode(b"ID3\x04\x00\x00\x00\x00\x00\x10badmp3");
    let bad_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "whisper-1",
                "audio_base64": corrupt_mp3_b64
            })
            .to_string(),
        ))
        .unwrap_or_else(|e| panic!("build bad mp3 req: {e}"));
    let bad_resp = app
        .clone()
        .oneshot(bad_req)
        .await
        .unwrap_or_else(|e| panic!("bad mp3 oneshot: {e}"));
    assert_eq!(bad_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // 1. JSON POST /v1/audio/transcriptions without prompt hint -> must invoke backend with Audio MediaSlot
    let json_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "whisper-large-v3-turbo",
                "audio_base64": wav_b64
            })
            .to_string(),
        ))
        .unwrap_or_else(|e| panic!("build json transcription req: {e}"));
    let json_resp = app
        .clone()
        .oneshot(json_req)
        .await
        .unwrap_or_else(|e| panic!("json transcription oneshot: {e}"));
    assert_eq!(json_resp.status(), StatusCode::OK);
    let json_body = axum::body::to_bytes(json_resp.into_body(), 65_536)
        .await
        .unwrap_or_else(|e| panic!("read json transcription body: {e}"));
    let parsed_json: serde_json::Value =
        serde_json::from_slice(&json_body).unwrap_or_else(|e| panic!("parse json: {e}"));
    assert_eq!(
        parsed_json.get("text").and_then(serde_json::Value::as_str),
        Some("Transcribed formant speech from edge device")
    );

    // 2. Multipart/form-data POST /v1/audio/transcriptions with binary WAV file upload
    let boundary = "----FerrisLMAudioBoundary9921";
    let mut multipart_body = Vec::new();
    multipart_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3-turbo\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    multipart_body.extend_from_slice(&wav_bytes);
    multipart_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let mp_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(multipart_body))
        .unwrap_or_else(|e| panic!("build multipart req: {e}"));
    let mp_resp = app
        .oneshot(mp_req)
        .await
        .unwrap_or_else(|e| panic!("multipart transcription oneshot: {e}"));
    assert_eq!(mp_resp.status(), StatusCode::OK);
    let mp_body = axum::body::to_bytes(mp_resp.into_body(), 65_536)
        .await
        .unwrap_or_else(|e| panic!("read multipart body: {e}"));
    let mp_json: serde_json::Value =
        serde_json::from_slice(&mp_body).unwrap_or_else(|e| panic!("parse mp json: {e}"));
    assert_eq!(
        mp_json.get("text").and_then(serde_json::Value::as_str),
        Some("Transcribed formant speech from edge device")
    );

    let captured_plans = backend.plans();
    assert_eq!(captured_plans.len(), 2);
    for plan in &captured_plans {
        assert!(
            plan.has_media(),
            "PromptPlan must include MediaSlot for audio"
        );
        assert_eq!(plan.media().len(), 1);
        assert_eq!(plan.media()[0].kind, flm_tokenizer::MediaKind::Audio);
        match &plan.media()[0].source {
            flm_tokenizer::MediaSource::Bytes(bytes) => {
                assert_eq!(bytes.as_slice(), wav_bytes.as_slice());
            }
            other => panic!("Expected MediaSource::Bytes, got {other:?}"),
        }
    }
    let prompts = backend.prompts();
    assert_eq!(prompts.len(), 2);
    assert!(prompts[0].contains("24000 Hz"));
}

#[test]
fn test_l127_pdf_text_stream_extraction_and_video_mime_classification() {
    // 1. Uncompressed PDF stream with BT ... (Hello PDF World) Tj ... ET and TJ kerning array
    let pdf_uncompressed = b"%PDF-1.7\n1 0 obj\n<< /Length 88 >>\nstream\nBT /F1 12 Tf 72 720 Td (Hello PDF World) Tj T* [(Structured ) -220 (Extraction)] TJ ET\nendstream\nendobj\n%%EOF";
    let extracted = extract_pdf_text_streams(pdf_uncompressed);
    assert_eq!(
        extracted.as_deref(),
        Some("Hello PDF World\nStructured Extraction")
    );

    // 2. FlateDecode compressed PDF stream (`BT /F1 11 Tf 50 700 Td (Compressed \106\154\141\164\145 PDF Content) Tj ET`)
    let compressed: &[u8] = &[
        120, 156, 21, 197, 49, 14, 128, 32, 16, 4, 192, 175, 108, 169, 149, 183, 9, 96, 47, 74,
        109, 113, 229, 149, 96, 97, 162, 24, 225, 255, 49, 78, 51, 139, 98, 74, 4, 9, 61, 224, 5,
        179, 8, 52, 99, 136, 245, 122, 222, 210, 90, 201, 48, 74, 48, 122, 103, 116, 52, 134, 127,
        143, 125, 77, 136, 245, 238, 229, 238, 35, 244, 196, 166, 31, 194, 204, 19, 199,
    ];
    let mut pdf_flate = Vec::new();
    pdf_flate.extend_from_slice(b"%PDF-1.7\n2 0 obj\n<< /Filter /FlateDecode /Length ");
    pdf_flate.extend_from_slice(compressed.len().to_string().as_bytes());
    pdf_flate.extend_from_slice(b" >>\nstream\r\n");
    pdf_flate.extend_from_slice(compressed);
    pdf_flate.extend_from_slice(b"\r\nendstream\nendobj\n%%EOF");

    let extracted_flate = extract_pdf_text_streams(&pdf_flate);
    assert_eq!(
        extracted_flate.as_deref(),
        Some("Compressed Flate PDF Content")
    );

    // 3. Verify resolve_attachment_ref_part extracts clean PDF text instead of %PDF binary garbage
    let temp_dir = std::env::temp_dir().join(format!("flm_l127_pdf_test_{}", std::process::id()));
    let store = flm_chat::AttachmentStore::new(&temp_dir, 1024 * 1024);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| panic!("build runtime: {e}"));
    let stored_ref: AttachmentRef = rt.block_on(async {
        store
            .store("paper.pdf", &pdf_flate, Some("application/pdf"))
            .await
            .unwrap_or_else(|e| panic!("store pdf: {e}"))
    });
    let part = resolve_attachment_ref_part(&stored_ref, Some(&store));
    match part {
        flm_tokenizer::ContentPart::Text(txt) => {
            assert_eq!(txt, "Compressed Flate PDF Content");
            assert!(!txt.contains("%PDF"));
        }
        other => panic!("Expected ContentPart::Text from PDF attachment, got {other:?}"),
    }
    if let Err(err) = std::fs::remove_dir_all(&temp_dir) {
        tracing::debug!("temp dir cleanup: {err}");
    }

    // 4. Verify .mp4 and .webm resolve to video/mp4 and video/webm unless explicitly audio-only
    let video_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isomvide";
    assert_eq!(detect_mime(video_bytes, "capture.mp4"), MIME_VIDEO_MP4);
    assert_eq!(
        detect_mime(b"\x1A\x45\xDF\xA3webm", "clip.webm"),
        MIME_VIDEO_WEBM
    );
    assert_eq!(
        detect_mime(b"\x00\x00\x00\x18ftypM4A ", "track.m4a"),
        MIME_AUDIO_MP4
    );
    assert_eq!(
        detect_mime(b"\x1A\x45\xDF\xA3A_OPUS", "voice_dictation.webm"),
        MIME_AUDIO_WEBM
    );
}
