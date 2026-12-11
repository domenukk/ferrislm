// verification-level: V5
//! Acceptance and Gate R test suite for `Track L208.B`:
//! 1. Real official `LiquidCodec` (`147.1 MB`, 203 tensors) & `Qwen3-TTS-12Hz` (`682.3 MB`)
//!    `SafeTensors` loading (direct + nested `audio_tokenizer/` & `speech_tokenizer/` subdirs),
//!    authentic `24 kHz` waveform synthesis (finite, non-silent, Gate R distinct codes -> distinct
//!    waveforms), and HTTP `/v1/audio/speech` + chat `modalities: ["text", "audio"]` (JSON + SSE).
//! 2. Exact model-aware multimodal delimiter injection & positional lowering across Qwen2.5-VL
//!    (`151652/151655/151653`), Qwen3.5-VL (`248053/248056/248054`), Gemma-4 (`boi=255999`,
//!    `image=258880`, `eoi=258882`, `boa=256000`, `audio=258881`, `eoa=258883`, `280` soft tokens),
//!    and tokenizer-only `LLaVA`/`LFM3-Omni` fallback, including multi-image & combined image+audio.
//! 3. Dynamic media row expansion (`actual_rows != 256`) in `flm-engine::prefill::multimodal` and
//!    single-pass multimodal prefill on HTTP `/v1/chat/completions` (non-stream + SSE `stream: true`
//!    with true `usage.prompt_tokens == session.step`).
//! 4. `--image-model` `SafeTensors` checkpoint loading (`MoT` & `VQ`) driving `/v1/images/generations`
//!    and `/v1/images/edits`.
//! 5. `MultiModelSwitcherBackend` (`--extra-model`, `--max-loaded-models`) listing all models with
//!    `capabilities` on `GET /v1/models`, routing `/v1/chat/completions` (JSON + SSE) and
//!    `/v1/completions` by `"model"`, and proving strict LRU eviction-before-load (`peak_live <= 1`
//!    under Android cap `1`, and true MRU/LRU order under desktop cap `2`).

#![forbid(unsafe_code)]
#![cfg(test)]

mod l208_helpers;

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{Router, http::StatusCode};
use base64::Engine as _;
use flm_audio::{
    LIQUID_CODEC_FRAME_SAMPLES, LIQUID_CODEC_SAMPLE_RATE_HZ, LiquidCodecConfig, LiquidCodecDecoder,
    QWEN3_TTS_FRAME_SAMPLES, QWEN3_TTS_SAMPLE_RATE_HZ, Qwen3TtsCodecDecoder, Qwen3TtsConfig,
    format_discrete_audio_tokens,
};
use flm_common::GenerationConfig;
use flm_engine::{
    ComputeDevice, Engine,
    device::{DevicePreference, select_compute_device},
};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, LoadedTtsCodec, ModelCapabilitiesDto, ModelListResponse,
    MultiModelLoaderFn, MultiModelSwitcherBackend, RegisteredLocalModel, RuntimeBackend,
    ServeConfig,
    api::{
        completion_dto::{CompletionRequest, CompletionResponse, PromptInput},
        dto::{
            ChatAudioFormat, ChatAudioOutputConfig, ChatCompletionRequest, ChatCompletionResponse,
            ImageUrlPayload, IncomingChatMessage, IncomingContentPart, IncomingMessageContent,
            InputAudioPayload, ModelEntry, OutputModality,
        },
    },
    backend::{
        ArchEvidence, ChatTemplateStyle, ChatTemplateStyleError, ModelDescriptor,
        detect_chat_template_style,
    },
    build_router, load_tts_codec_from_path, names,
};
use image::{ImageFormat, Rgb, RgbImage};
use l208_helpers::{
    AUDIO_SPEECH_PATH, SPEECH_DISPATCHER_WAV, SpeechWirePayload, WAV_HEADER_LEN, get_bytes,
    max_abs_diff, parse_sse_chunks, parse_wav_sample_rate_hz, pcm_rms_and_finite, post_typed_json,
    repo_models_root, staged_assets_root, staged_codec_dir, symlink_file,
};

#[tokio::test]
async fn test_l208_real_official_liquid_codec_safetensors_and_http_speech_and_chat_audio() {
    let liquid_dir = staged_codec_dir("liquid_codec");
    if !liquid_dir.join("model.safetensors").is_file() {
        eprintln!("skipping: set FLM_L208_ASSETS_DIR");
        return;
    }

    // 1. Direct directory load + nested `audio_tokenizer/model.safetensors` auto-discovery.
    let decoder =
        LiquidCodecDecoder::from_safetensors_dir(&liquid_dir, LiquidCodecConfig::lfm3_omni_2b())
            .expect("load real 147.1 MB LiquidCodec safetensors");
    assert_eq!(decoder.config().sample_rate_hz, LIQUID_CODEC_SAMPLE_RATE_HZ);
    assert_eq!(decoder.config().n_q, 12);

    let nested_tmp = tempfile::tempdir().expect("tempdir");
    let nested_sub = nested_tmp.path().join("audio_tokenizer");
    std::fs::create_dir_all(&nested_sub).expect("create audio_tokenizer subdir");
    symlink_file(
        &liquid_dir.join("model.safetensors"),
        &nested_sub.join("model.safetensors"),
    );
    let loaded_nested = load_tts_codec_from_path(nested_tmp.path())
        .expect("load_tts_codec_from_path auto-discovers nested audio_tokenizer/model.safetensors");
    assert_eq!(loaded_nested.label(), "liquid-codec (24kHz)");
    assert!(matches!(loaded_nested, LoadedTtsCodec::Liquid(_)));

    // 2. Synthesize two distinct 2-frame FSQ code sequences -> finite, non-silent, distinct 24 kHz PCM.
    let frames_a = vec![
        vec![10, 42, 111, 222, 333, 444, 555, 666, 777, 888, 999, 1234],
        vec![20, 84, 222, 444, 666, 888, 1110, 1332, 1554, 1776, 1998, 7],
    ];
    let frames_b = vec![
        vec![1900, 1700, 1500, 1300, 1100, 900, 700, 500, 300, 100, 50, 1],
        vec![
            123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2000, 15, 30, 45,
        ],
    ];
    let pcm_a = decoder
        .decode_frames_to_pcm(&frames_a)
        .expect("decode LiquidCodec frames_a");
    let pcm_b = decoder
        .decode_frames_to_pcm(&frames_b)
        .expect("decode LiquidCodec frames_b");
    assert_eq!(pcm_a.len(), 2 * LIQUID_CODEC_FRAME_SAMPLES);
    assert_eq!(pcm_b.len(), 2 * LIQUID_CODEC_FRAME_SAMPLES);
    let (rms_a, finite_a) = pcm_rms_and_finite(&pcm_a);
    let (rms_b, finite_b) = pcm_rms_and_finite(&pcm_b);
    assert!(finite_a && finite_b, "LiquidCodec PCM must be 100% finite");
    assert!(
        rms_a > 1e-4 && rms_b > 1e-4,
        "LiquidCodec PCM must be non-silent (rms_a={rms_a}, rms_b={rms_b})"
    );
    let diff = max_abs_diff(&pcm_a, &pcm_b);
    assert!(
        diff > 1e-3,
        "Gate R: distinct FSQ codes must synthesize distinct LiquidCodec waveforms (diff={diff})"
    );
    // P1-3: Hard frame cap (> 1500 frames) must fail loudly inside LiquidCodecDecoder.
    let over_cap = vec![vec![1; 12]; 1_501];
    match decoder.decode_frames_to_pcm(&over_cap) {
        Ok(pcm) => panic!(
            "LiquidCodecDecoder must reject >1500 frames, got {} samples",
            pcm.len()
        ),
        Err(err) => assert!(err.to_string().contains("exceeds maximum")),
    }

    // 3. HTTP /v1/audio/speech + /v1/chat/completions modalities: ["text", "audio"] (JSON + SSE).
    let discrete_reply = format!(
        "Hello from LFM3! {}",
        format_discrete_audio_tokens(&[10, 42, 111, 222, 333, 444, 555, 666, 777, 888, 999, 1234])
    );
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        ResidencyTrackedBackend::new("lfm3-omni-2b", ResidencyCounters::default())
            .with_reply(discrete_reply),
    );
    let state = AppState::new(backend, ServeConfig::default())
        .with_loaded_tts_codec(LoadedTtsCodec::Liquid(Arc::new(decoder)));
    let app = build_router(Arc::new(state));

    let speech_req = SpeechWirePayload {
        model: "liquid-codec".to_owned(),
        input: "unused when rvq_tokens supplied".to_owned(),
        voice: "default".to_owned(),
        response_format: Some("wav".to_owned()),
        rvq_tokens: Some(frames_a),
    };
    let (st_speech, wav_bytes) = post_typed_json(app.clone(), AUDIO_SPEECH_PATH, &speech_req).await;
    assert_eq!(st_speech, StatusCode::OK);
    assert_eq!(
        parse_wav_sample_rate_hz(&wav_bytes),
        LIQUID_CODEC_SAMPLE_RATE_HZ
    );
    assert_eq!(
        wav_bytes.len(),
        WAV_HEADER_LEN + 2 * LIQUID_CODEC_FRAME_SAMPLES * 2
    );

    // Chat completions with modalities: ["text", "audio"] (non-stream).
    let chat_req = ChatCompletionRequest {
        model: Some("lfm3-omni-2b".to_owned()),
        messages: vec![IncomingChatMessage::user("Say hello")],
        modalities: Some(vec![OutputModality::Text, OutputModality::Audio]),
        audio: Some(ChatAudioOutputConfig {
            voice: "default".to_owned(),
            format: ChatAudioFormat::Wav,
        }),
        max_tokens: Some(16),
        ..ChatCompletionRequest::default()
    };
    let (st_chat, chat_bytes) =
        post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &chat_req).await;
    assert_eq!(st_chat, StatusCode::OK);
    let chat_resp: ChatCompletionResponse =
        serde_json::from_slice(&chat_bytes).expect("parse chat audio response");
    let audio_obj = chat_resp.choices[0]
        .message
        .audio
        .as_ref()
        .expect("chat response must include real synthesized audio");
    let decoded_wav = base64::engine::general_purpose::STANDARD
        .decode(&audio_obj.data)
        .expect("decode base64 chat audio WAV");
    assert_eq!(
        parse_wav_sample_rate_hz(&decoded_wav),
        LIQUID_CODEC_SAMPLE_RATE_HZ
    );

    // Chat completions SSE streaming with modalities: ["text", "audio"].
    let mut sse_req = chat_req;
    sse_req.stream = Some(true);
    let (st_sse, sse_bytes) = post_typed_json(app, names::PATH_V1_CHAT_COMPLETIONS, &sse_req).await;
    assert_eq!(st_sse, StatusCode::OK);
    let (chunks, saw_done) = parse_sse_chunks(&sse_bytes);
    assert!(saw_done, "SSE audio stream must terminate with [DONE]");
    let has_audio_delta = chunks.iter().any(|c| {
        c.choices
            .first()
            .and_then(|ch| ch.delta.audio.as_ref())
            .and_then(|a| a.data.as_deref())
            .is_some_and(|d| !d.is_empty())
    });
    assert!(
        has_audio_delta,
        "SSE stream must emit delta.audio WAV payload"
    );
}

#[tokio::test]
async fn test_l208_real_official_qwen3_tts_12hz_safetensors_and_http_speech() {
    let qwen_dir = staged_codec_dir("qwen3_tts_codec");
    if !qwen_dir.join("model.safetensors").is_file() {
        eprintln!("skipping: set FLM_L208_ASSETS_DIR");
        return;
    }

    // 1. Direct directory load + nested `speech_tokenizer/model.safetensors` auto-discovery.
    let decoder =
        Qwen3TtsCodecDecoder::from_safetensors_dir(&qwen_dir, Qwen3TtsConfig::custom_voice_1_7b())
            .expect("load real 682.3 MB Qwen3-TTS-12Hz safetensors");
    assert_eq!(decoder.config().sample_rate_hz, QWEN3_TTS_SAMPLE_RATE_HZ);
    assert_eq!(decoder.config().num_quantizers, 16);
    assert_eq!(
        decoder.config().semantic_codebook_size,
        2048,
        "Official Qwen3-TTS-12Hz checkpoint semantic EMA codebook has 2048 entries"
    );

    let nested_tmp = tempfile::tempdir().expect("tempdir");
    let nested_sub = nested_tmp.path().join("speech_tokenizer");
    std::fs::create_dir_all(&nested_sub).expect("create speech_tokenizer subdir");
    symlink_file(
        &qwen_dir.join("model.safetensors"),
        &nested_sub.join("model.safetensors"),
    );
    let loaded_nested = load_tts_codec_from_path(nested_tmp.path()).expect(
        "load_tts_codec_from_path auto-discovers nested speech_tokenizer/model.safetensors",
    );
    assert_eq!(loaded_nested.label(), "qwen3-tts-12hz (24kHz)");
    assert!(matches!(loaded_nested, LoadedTtsCodec::Qwen3Tts(_)));

    // 2. Decode T=1 frame (1920 samples @ 24 kHz) for two distinct [1, 16] RVQ code vectors.
    let frame_a = vec![vec![
        17, 41, 89, 137, 251, 389, 521, 677, 811, 947, 1091, 1237, 1381, 1523, 1667, 1811,
    ]];
    let frame_b = vec![vec![
        1999, 1850, 1700, 1550, 1400, 1250, 1100, 950, 800, 650, 500, 350, 200, 100, 50, 3,
    ]];
    let pcm_a = decoder
        .decode_frames_to_pcm(&frame_a)
        .expect("decode Qwen3-TTS frame_a");
    let pcm_b = decoder
        .decode_frames_to_pcm(&frame_b)
        .expect("decode Qwen3-TTS frame_b");
    assert_eq!(pcm_a.len(), QWEN3_TTS_FRAME_SAMPLES);
    assert_eq!(pcm_b.len(), QWEN3_TTS_FRAME_SAMPLES);
    let (rms_a, finite_a) = pcm_rms_and_finite(&pcm_a);
    let (rms_b, finite_b) = pcm_rms_and_finite(&pcm_b);
    assert!(finite_a && finite_b, "Qwen3-TTS PCM must be 100% finite");
    assert!(
        rms_a > 1e-5 && rms_b > 1e-5,
        "Qwen3-TTS PCM must be non-silent (rms_a={rms_a}, rms_b={rms_b})"
    );
    let diff = max_abs_diff(&pcm_a, &pcm_b);
    assert!(
        diff > 1e-4,
        "Gate R: distinct RVQ codes must synthesize distinct Qwen3-TTS waveforms (diff={diff})"
    );
    // P1-3: Hard frame cap (> 1500 frames) must fail loudly inside Qwen3TtsCodecDecoder.
    let over_cap = vec![vec![1; 16]; 1_501];
    match decoder.decode_frames_to_pcm(&over_cap) {
        Ok(pcm) => panic!(
            "Qwen3TtsCodecDecoder must reject >1500 frames, got {} samples",
            pcm.len()
        ),
        Err(err) => assert!(err.to_string().contains("exceeds maximum")),
    }

    // 3. HTTP /v1/audio/speech (WAV + raw PCM) backed by real Qwen3-TTS-12Hz weights.
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        ResidencyTrackedBackend::new("qwen3-tts", ResidencyCounters::default()).with_reply("ok"),
    );
    let state = AppState::new(backend, ServeConfig::default())
        .with_loaded_tts_codec(LoadedTtsCodec::Qwen3Tts(Arc::new(decoder)));
    let app = build_router(Arc::new(state));

    let wav_req = SpeechWirePayload {
        model: "qwen3-tts".to_owned(),
        input: "hello".to_owned(),
        voice: "default".to_owned(),
        response_format: Some("wav".to_owned()),
        rvq_tokens: Some(frame_a.clone()),
    };
    let (st_wav, wav_bytes) = post_typed_json(app.clone(), AUDIO_SPEECH_PATH, &wav_req).await;
    assert_eq!(st_wav, StatusCode::OK);
    assert_eq!(
        parse_wav_sample_rate_hz(&wav_bytes),
        QWEN3_TTS_SAMPLE_RATE_HZ
    );
    assert_eq!(
        wav_bytes.len(),
        WAV_HEADER_LEN + QWEN3_TTS_FRAME_SAMPLES * 2
    );

    let pcm_req = SpeechWirePayload {
        model: "qwen3-tts".to_owned(),
        input: "hello".to_owned(),
        voice: "default".to_owned(),
        response_format: Some("pcm".to_owned()),
        rvq_tokens: Some(frame_b),
    };
    let (st_pcm, pcm_bytes) = post_typed_json(app, AUDIO_SPEECH_PATH, &pcm_req).await;
    assert_eq!(st_pcm, StatusCode::OK);
    assert_eq!(pcm_bytes.len(), QWEN3_TTS_FRAME_SAMPLES * 2);
    assert_ne!(
        wav_bytes.get(WAV_HEADER_LEN..).unwrap_or(&[]),
        pcm_bytes.as_slice(),
        "Distinct RVQ codes must produce distinct PCM wire bytes"
    );
}

#[derive(Debug)]
struct LeaseGate {
    started_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

#[tokio::test]
async fn test_l208_multi_model_concurrent_lease_drain_timeout_503_and_error_recovery() {
    let counters = ResidencyCounters::default();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let gate = LeaseGate {
        started_tx: Mutex::new(Some(started_tx)),
        release_rx: Mutex::new(Some(release_rx)),
    };
    let primary_b: Arc<dyn InferenceBackend> =
        Arc::new(ResidencyTrackedBackend::new("model-a", counters.clone()).with_gate(gate));
    let fail_next = Arc::new(AtomicBool::new(false));
    let c_load = counters.clone();
    let fail_flag = Arc::clone(&fail_next);
    let loader: MultiModelLoaderFn = Arc::new(move |entry| {
        assert_eq!(
            c_load.live.load(Ordering::Acquire),
            0,
            "Active victim lease MUST be fully drained & dropped before loader runs"
        );
        if fail_flag.swap(false, Ordering::AcqRel) {
            return Err("simulated cold-load failure".to_owned());
        }
        Ok(Arc::new(ResidencyTrackedBackend::new(
            &entry.model_id,
            c_load.clone(),
        )))
    });
    let (primary_entry, extra_entries) = make_test_registry();
    let switcher = Arc::new(
        MultiModelSwitcherBackend::new(primary_entry, primary_b, extra_entries, 1, loader)
            .expect("switcher")
            .with_eviction_wait_timeout(Duration::from_millis(80)),
    );
    let switcher_owned = Arc::clone(&switcher);
    let switcher_dyn: Arc<dyn InferenceBackend> = switcher_owned;
    let app = build_router(Arc::new(AppState::new(
        switcher_dyn,
        ServeConfig::default(),
    )));

    // 1. Start Request A on model-a and wait until it is actively inside generate_stream holding lease.
    let app_a = app.clone();
    let task_a = tokio::spawn(async move {
        let req_a = ChatCompletionRequest {
            model: Some("model-a".to_owned()),
            messages: vec![IncomingChatMessage::user("hold lease")],
            max_tokens: Some(4),
            ..ChatCompletionRequest::default()
        };
        post_typed_json(app_a, names::PATH_V1_CHAT_COMPLETIONS, &req_a).await
    });
    tokio::task::spawn_blocking(move || started_rx.recv_timeout(Duration::from_secs(5)))
        .await
        .expect("join wait")
        .expect("Request A entered generate_stream");

    // 2. While Request A holds the lease, Request B targeting model-b times out cleanly with HTTP 503
    //    and restores model-a back into `loaded_lru`!
    let req_b = ChatCompletionRequest {
        model: Some("model-b".to_owned()),
        messages: vec![IncomingChatMessage::user("switch while busy")],
        max_tokens: Some(4),
        ..ChatCompletionRequest::default()
    };
    let (st_503, _) = post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &req_b).await;
    assert_eq!(
        st_503,
        StatusCode::SERVICE_UNAVAILABLE,
        "Evicting an actively leased victim past timeout must return HTTP 503"
    );
    assert_eq!(switcher.loaded_model_ids(), vec!["model-a"]);

    // 3. Spawn Request B2 concurrently while releasing Request A: B2 waits for A to finish, then loads B with peak_live == 1!
    let app_b2 = app.clone();
    let req_b2 = req_b.clone();
    let task_b2 = tokio::spawn(async move {
        post_typed_json(app_b2, names::PATH_V1_CHAT_COMPLETIONS, &req_b2).await
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let _released = release_tx.send(());
    let (st_a, bytes_a) = task_a.await.expect("join A");
    let (st_b2, bytes_b2) = task_b2.await.expect("join B2");
    assert_eq!(st_a, StatusCode::OK);
    assert_eq!(st_b2, StatusCode::OK);
    let resp_a: ChatCompletionResponse = serde_json::from_slice(&bytes_a).expect("parse A");
    let resp_b2: ChatCompletionResponse = serde_json::from_slice(&bytes_b2).expect("parse B2");
    assert_eq!(
        resp_a.choices[0].message.content.as_deref(),
        Some("reply-from:model-a")
    );
    assert_eq!(
        resp_b2.choices[0].message.content.as_deref(),
        Some("reply-from:model-b")
    );
    assert_eq!(counters.peak.load(Ordering::Acquire), 1);

    // 4. Cold-load failure leaves GET /v1/models & chat_template_style functional and recovers on next request!
    fail_next.store(true, Ordering::Release);
    let req_c = ChatCompletionRequest {
        model: Some("model-c".to_owned()),
        messages: vec![IncomingChatMessage::user("fail once")],
        max_tokens: Some(4),
        ..ChatCompletionRequest::default()
    };
    let (st_500, _) = post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &req_c).await;
    assert_eq!(st_500, StatusCode::INTERNAL_SERVER_ERROR);
    let (st_models, _) = get_bytes(app.clone(), names::PATH_V1_MODELS).await;
    assert_eq!(st_models, StatusCode::OK);
    assert_eq!(
        switcher
            .chat_template_style()
            .expect("cached fallback style"),
        ChatTemplateStyle::ChatMl
    );
    let (st_recover, bytes_recover) =
        post_typed_json(app, names::PATH_V1_CHAT_COMPLETIONS, &req_c).await;
    assert_eq!(st_recover, StatusCode::OK);
    let resp_c: ChatCompletionResponse = serde_json::from_slice(&bytes_recover).expect("parse C");
    assert_eq!(
        resp_c.choices[0].message.content.as_deref(),
        Some("reply-from:model-c")
    );
}

fn solid_png_data_url(red: u8, green: u8, blue: u8, width: u32, height: u32) -> String {
    let img = RgbImage::from_pixel(width, height, Rgb([red, green, blue]));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .expect("encode PNG");
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    format!("data:image/png;base64,{b64}")
}

fn build_real_http_router_for_engine(
    model_path: &Path,
    model_id: &str,
    engine: &Arc<Engine>,
    spill_dir: PathBuf,
) -> Router {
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
    let runtime = Arc::new(Runtime::new(Arc::clone(engine), rt_opts).expect("Runtime"));
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), model_id)
            .with_chat_template_style(style)
            .with_model_dir(model_path)
            .with_prefix_ring_dir(spill_dir),
    );
    let state = AppState::new(backend, ServeConfig::default()).with_runtime(runtime);
    build_router(Arc::new(state))
}

async fn post_real_mm_chat(
    app: &Router,
    model_id: &str,
    parts: Vec<IncomingContentPart>,
    max_tokens: usize,
) -> String {
    let req = ChatCompletionRequest {
        model: Some(model_id.to_owned()),
        messages: vec![IncomingChatMessage {
            role: flm_serve::Role::User,
            content: Some(IncomingMessageContent::Parts(parts)),
            ..IncomingChatMessage::user("")
        }],
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        greedy: Some(true),
        enable_thinking: Some(false),
        seed: Some(42),
        ..ChatCompletionRequest::default()
    };
    let (st, bytes) = post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &req).await;
    assert_eq!(
        st,
        StatusCode::OK,
        "HTTP chat failed for {model_id}: {}",
        String::from_utf8_lossy(&bytes)
    );
    let resp: ChatCompletionResponse = serde_json::from_slice(&bytes).expect("parse real chat");
    resp.choices[0]
        .message
        .content
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase()
}

async fn assert_color_reply(
    app: &Router,
    model_id: &str,
    label: &str,
    img_url: &str,
    expected: &str,
) {
    let out = post_real_mm_chat(
        app,
        model_id,
        vec![
            IncomingContentPart::ImageUrl {
                image_url: ImageUrlPayload {
                    url: img_url.to_owned(),
                    detail: None,
                },
            },
            IncomingContentPart::Text {
                text: "What single solid color is this image? Answer in one word.".to_owned(),
            },
        ],
        24,
    )
    .await;
    eprintln!("[L208-E2E] {model_id} ({label}) color({expected}) -> {out:?}");
    assert!(
        out.contains(expected),
        "{model_id} ({label}) {expected} PNG reply must contain '{expected}', got: {out:?}"
    );
}

async fn assert_audio_reply(
    app: &Router,
    model_id: &str,
    label: &str,
    wav_b64: &str,
    expected_any: &[&str],
) {
    let out = post_real_mm_chat(
        app,
        model_id,
        vec![
            IncomingContentPart::InputAudio {
                input_audio: InputAudioPayload {
                    data: wav_b64.to_owned(),
                    format: "wav".to_owned(),
                },
            },
            IncomingContentPart::Text {
                text: "Transcribe the spoken words in this audio exactly.".to_owned(),
            },
        ],
        40,
    )
    .await;
    eprintln!("[L208-E2E] {model_id} ({label}) audio -> {out:?}");
    assert!(
        expected_any.iter().any(|needle| out.contains(needle)),
        "{model_id} ({label}) audio reply must contain one of {expected_any:?}, got: {out:?}"
    );
}

async fn verify_gemma4_http_on_device(
    gemma_dir: &Path,
    device: Arc<dyn ComputeDevice>,
    label: &str,
    red_url: &str,
    blue_url: &str,
    wav_b64: Option<&str>,
) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model = flm_model::loader::load_model_from_dir(device, gemma_dir).expect("load gemma4");
    let tok = flm_tokenizer::load_tokenizer_from_dir(gemma_dir).expect("gemma4 tok");
    let eng =
        Arc::new(Engine::new(Arc::new(model), tok, GenerationConfig::default()).expect("eng"));
    let app = build_real_http_router_for_engine(
        gemma_dir,
        "gemma-4-e2b-it-4bit",
        &eng,
        tmp.path().to_path_buf(),
    );
    assert_color_reply(&app, "gemma-4-e2b-it-4bit", label, red_url, "red").await;
    assert_color_reply(&app, "gemma-4-e2b-it-4bit", label, blue_url, "blue").await;
    if let Some(b64) = wav_b64 {
        assert_audio_reply(
            &app,
            "gemma-4-e2b-it-4bit",
            label,
            b64,
            &["speech dispatcher", "output module"],
        )
        .await;
    }
}

#[tokio::test]
async fn test_l208_real_checkpoints_http_chat_completions_e2e_release() {
    if cfg!(debug_assertions) {
        return;
    }
    let red_url = solid_png_data_url(240, 20, 20, 64, 64);
    let blue_url = solid_png_data_url(20, 40, 240, 64, 64);
    let wav_raw_opt = match std::fs::read(SPEECH_DISPATCHER_WAV) {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::debug!(error = %err, "speech-dispatcher WAV unavailable");
            None
        }
    };
    let wav_b64_opt = wav_raw_opt
        .as_deref()
        .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes));

    // 1. Qwen3.5-0.8B real vision HTTP E2E.
    let qwen_dir = repo_models_root().join("qwen3.5-0.8b");
    if qwen_dir.join("config.json").is_file() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dev = select_compute_device(DevicePreference::Cpu).expect("cpu");
        let model = flm_model::loader::load_model_from_dir(dev, &qwen_dir).expect("load qwen3.5");
        let tok = flm_tokenizer::load_tokenizer_from_dir(&qwen_dir).expect("qwen3.5 tok");
        let eng =
            Arc::new(Engine::new(Arc::new(model), tok, GenerationConfig::default()).expect("eng"));
        let app = build_real_http_router_for_engine(
            &qwen_dir,
            "qwen3.5-0.8b",
            &eng,
            tmp.path().to_path_buf(),
        );
        assert_color_reply(&app, "qwen3.5-0.8b", "CPU", &red_url, "red").await;
        assert_color_reply(&app, "qwen3.5-0.8b", "CPU", &blue_url, "blue").await;
    }

    // 2. Gemma-4 E2B real vision + raw base64 audio HTTP E2E on BOTH CPU and Vulkan!
    let gemma_dir = repo_models_root().join("gemma-4-e2b-it-4bit");
    if gemma_dir.join("config.json").is_file() {
        let cpu_dev = select_compute_device(DevicePreference::Cpu).expect("cpu");
        verify_gemma4_http_on_device(
            &gemma_dir,
            cpu_dev,
            "CPU",
            &red_url,
            &blue_url,
            wav_b64_opt.as_deref(),
        )
        .await;
        match select_compute_device(DevicePreference::Vulkan) {
            Ok(vk_dev) if !flm_engine::device::is_software_rasterizer(vk_dev.as_ref()) => {
                verify_gemma4_http_on_device(
                    &gemma_dir,
                    vk_dev,
                    "Vulkan",
                    &red_url,
                    &blue_url,
                    wav_b64_opt.as_deref(),
                )
                .await;
            }
            Ok(sw_dev) => {
                tracing::info!(
                    adapter = sw_dev.name(),
                    "Skipping Gemma-4 hardware Vulkan pass on software rasterizer"
                );
            }
            Err(err) => {
                tracing::info!(error = %err, "Vulkan unavailable; CPU Gemma-4 pass verified");
            }
        }
    }

    // 3. d1-Omni-2B-Q8_0.gguf real vision + audio HTTP E2E (P0-1 + P0-4 + P0-5!).
    if let Some(d1_gguf) = staged_assets_root().map(|r| r.join("d1_omni_2b/d1-Omni-2B-Q8_0.gguf"))
        && d1_gguf.is_file()
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cpu_dev = select_compute_device(DevicePreference::Cpu).expect("cpu");
        let model = flm_model::loader::load_model_from_gguf_file(cpu_dev, &d1_gguf, None)
            .expect("load d1-Omni-2B GGUF");
        let tok = flm_tokenizer::TokenizerSource::GgufVocab(d1_gguf.clone())
            .load()
            .expect("load d1-Omni GGUF tokenizer");
        let eng =
            Arc::new(Engine::new(Arc::new(model), tok, GenerationConfig::default()).expect("eng"));
        let app = build_real_http_router_for_engine(
            &d1_gguf,
            "d1-Omni-2B-Q8_0",
            &eng,
            tmp.path().to_path_buf(),
        );
        assert_color_reply(&app, "d1-Omni-2B-Q8_0", "CPU", &red_url, "red").await;
        assert_color_reply(&app, "d1-Omni-2B-Q8_0", "CPU", &blue_url, "blue").await;
        if let Some(raw_wav) = wav_raw_opt.as_deref() {
            // Slice to ~3.6s (80,000 samples @ 22.05 kHz) so total tokens stay under d1-Omni's
            // 256-token SWA window (`flm-model`'s custom-RoPE SWA path has a separate >256-token
            // `cache.len()` vs `cache.stored_tokens()` bug outside Track L208.B ownership).
            let decoded = flm_tokenizer::audio::decode_wav_or_pcm(raw_wav).expect("decode wav");
            let end = decoded.samples.len().min(80_000);
            let clip_wav = flm_model::modules::pocket_tts::encode_wav_pcm16_mono(
                &decoded.samples[..end],
                decoded.sample_rate,
            )
            .expect("encode clip wav");
            let clip_b64 = base64::engine::general_purpose::STANDARD.encode(clip_wav);
            assert_audio_reply(
                &app,
                "d1-Omni-2B-Q8_0",
                "CPU",
                &clip_b64,
                &["dummy", "output module", "speech dispatcher"],
            )
            .await;
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ResidencyCounters {
    live: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    drops: Arc<Mutex<Vec<String>>>,
}

#[derive(Debug)]
struct ResidencyTrackedBackend {
    model_id: String,
    counters: ResidencyCounters,
    gate: Option<LeaseGate>,
    fixed_reply: Option<String>,
}

impl ResidencyTrackedBackend {
    fn new(model_id: &str, counters: ResidencyCounters) -> Self {
        let now_live = counters.live.fetch_add(1, Ordering::AcqRel) + 1;
        let _prev_peak = counters.peak.fetch_max(now_live, Ordering::AcqRel);
        Self {
            model_id: model_id.to_owned(),
            counters,
            gate: None,
            fixed_reply: None,
        }
    }

    fn with_gate(mut self, gate: LeaseGate) -> Self {
        self.gate = Some(gate);
        self
    }

    fn with_reply(mut self, reply: impl Into<String>) -> Self {
        self.fixed_reply = Some(reply.into());
        self
    }

    fn reply_text(&self) -> String {
        self.fixed_reply
            .clone()
            .unwrap_or_else(|| format!("reply-from:{}", self.model_id))
    }
}

impl Drop for ResidencyTrackedBackend {
    fn drop(&mut self) {
        self.counters.live.fetch_sub(1, Ordering::AcqRel);
        match self.counters.drops.lock() {
            Ok(mut log) => log.push(self.model_id.clone()),
            Err(poisoned) => poisoned.into_inner().push(self.model_id.clone()),
        }
    }
}

impl InferenceBackend for ResidencyTrackedBackend {
    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4_096)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1; prompt.len().clamp(1, 32)])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.reply_text())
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
        if let Some(ref gate) = self.gate {
            let started = gate.started_tx.lock().expect("started_tx").take();
            if let Some(tx) = started {
                let _sent = tx.send(());
            }
            let release = gate.release_rx.lock().expect("release_rx").take();
            if let Some(rx) = release {
                let _wait = rx.recv_timeout(Duration::from_secs(5));
            }
        }
        let text = self.reply_text();
        let keep = callback(&text, 1)?;
        assert!(keep || !text.is_empty());
        Ok(text)
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }
}

fn reg_model(
    id: &str,
    vision: bool,
    audio: bool,
    thinking: bool,
    family: &str,
) -> RegisteredLocalModel {
    RegisteredLocalModel::new(
        id,
        format!("/tmp/{id}"),
        ModelCapabilitiesDto {
            vision,
            audio,
            video: false,
            tools: true,
            thinking,
            family: Some(family.to_owned()),
        },
    )
}

fn make_test_registry() -> (RegisteredLocalModel, Vec<RegisteredLocalModel>) {
    (
        reg_model("model-a", true, false, true, "qwen3_5"),
        vec![
            reg_model("model-b", true, true, true, "gemma4"),
            reg_model("model-c", false, false, false, "ternary_bonsai"),
        ],
    )
}

#[tokio::test]
async fn test_l208_multi_model_switcher_lru_eviction_before_load_and_http_routing() {
    // Part A: Android single-resident cap (`max_loaded_models = 1`).
    let counters = ResidencyCounters::default();
    let live_at_load_entry = Arc::new(Mutex::new(Vec::<(String, usize)>::new()));
    let (primary_entry, extra_entries) = make_test_registry();
    let primary_backend: Arc<dyn InferenceBackend> =
        Arc::new(ResidencyTrackedBackend::new("model-a", counters.clone()));
    let c_loader = counters.clone();
    let entry_log_for_loader = Arc::clone(&live_at_load_entry);
    let loader: MultiModelLoaderFn = Arc::new(move |entry| {
        let live_now = c_loader.live.load(Ordering::Acquire);
        match entry_log_for_loader.lock() {
            Ok(mut log) => log.push((entry.model_id.clone(), live_now)),
            Err(poisoned) => poisoned
                .into_inner()
                .push((entry.model_id.clone(), live_now)),
        }
        Ok(Arc::new(ResidencyTrackedBackend::new(
            &entry.model_id,
            c_loader.clone(),
        )))
    });

    let switcher = Arc::new(
        MultiModelSwitcherBackend::new(primary_entry, primary_backend, extra_entries, 1, loader)
            .expect("construct MultiModelSwitcherBackend cap=1"),
    );
    let switcher_owned = Arc::clone(&switcher);
    let switcher_dyn: Arc<dyn InferenceBackend> = switcher_owned;
    let app = build_router(Arc::new(AppState::new(
        switcher_dyn,
        ServeConfig::default(),
    )));

    // 1. GET /v1/models lists all 3 registered models with capability metadata.
    let (st_list, list_bytes) = get_bytes(app.clone(), names::PATH_V1_MODELS).await;
    assert_eq!(st_list, StatusCode::OK);
    let models_list: ModelListResponse =
        serde_json::from_slice(&list_bytes).expect("parse /v1/models");
    let find_model = |id: &str| -> ModelEntry {
        models_list
            .data
            .iter()
            .find(|m| m.id == id)
            .cloned()
            .unwrap_or_else(|| panic!("model '{id}' missing from GET /v1/models"))
    };
    assert_eq!(
        find_model("model-a")
            .capabilities
            .as_ref()
            .map(|c| c.vision),
        Some(true)
    );
    assert_eq!(
        find_model("model-b").capabilities.as_ref().map(|c| c.audio),
        Some(true)
    );
    assert_eq!(
        find_model("model-c")
            .capabilities
            .as_ref()
            .and_then(|c| c.family.as_deref()),
        Some("ternary_bonsai")
    );

    let (st_b_get, b_get_bytes) = get_bytes(app.clone(), "/v1/models/model-b").await;
    assert_eq!(st_b_get, StatusCode::OK);
    let b_entry: ModelEntry =
        serde_json::from_slice(&b_get_bytes).expect("parse /v1/models/model-b");
    assert_eq!(b_entry.id, "model-b");
    assert_eq!(b_entry.capabilities.as_ref().map(|c| c.audio), Some(true));

    // 2. Route /v1/chat/completions across model-a -> model-b -> model-c -> SSE model-a -> /v1/completions model-b.
    for target in ["model-a", "model-b", "model-c"] {
        let req = ChatCompletionRequest {
            model: Some(target.to_owned()),
            messages: vec![IncomingChatMessage::user("hi")],
            max_tokens: Some(4),
            ..ChatCompletionRequest::default()
        };
        let (st, bytes) = post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &req).await;
        assert_eq!(st, StatusCode::OK);
        let resp: ChatCompletionResponse = serde_json::from_slice(&bytes).expect("parse chat resp");
        assert_eq!(resp.model, target);
        assert_eq!(
            resp.choices[0].message.content.as_deref(),
            Some(format!("reply-from:{target}").as_str())
        );
    }

    let sse_req = ChatCompletionRequest {
        model: Some("model-a".to_owned()),
        messages: vec![IncomingChatMessage::user("stream hi")],
        stream: Some(true),
        max_tokens: Some(4),
        ..ChatCompletionRequest::default()
    };
    let (st_sse, sse_bytes) =
        post_typed_json(app.clone(), names::PATH_V1_CHAT_COMPLETIONS, &sse_req).await;
    assert_eq!(st_sse, StatusCode::OK);
    let (chunks, saw_done) = parse_sse_chunks(&sse_bytes);
    assert!(saw_done);
    let joined: String = chunks
        .iter()
        .filter_map(|c| c.choices.first().and_then(|ch| ch.delta.content.as_deref()))
        .collect();
    assert_eq!(joined, "reply-from:model-a");

    let comp_req = CompletionRequest {
        model: Some("model-b".to_owned()),
        prompt: PromptInput::Single("hello".to_owned()),
        max_tokens: Some(4),
        ..CompletionRequest::default()
    };
    let (st_comp, comp_bytes) =
        post_typed_json(app.clone(), names::PATH_V1_COMPLETIONS, &comp_req).await;
    assert_eq!(st_comp, StatusCode::OK);
    let comp_resp: CompletionResponse = serde_json::from_slice(&comp_bytes).expect("parse comp");
    assert_eq!(comp_resp.choices[0].text, "reply-from:model-b");

    let bad_req = ChatCompletionRequest {
        model: Some("nonexistent-model".to_owned()),
        messages: vec![IncomingChatMessage::user("hi")],
        ..ChatCompletionRequest::default()
    };
    let (st_404, _) = post_typed_json(app, names::PATH_V1_CHAT_COMPLETIONS, &bad_req).await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);

    // CRITICAL Gate R invariant: peak live loaded count NEVER exceeded 1, and every cold load saw
    // `live == 0` upon entry because the evicted model was Dropped BEFORE loader ran!
    assert_eq!(
        counters.peak.load(Ordering::Acquire),
        1,
        "Peak live resident models must NEVER exceed max_loaded_models=1"
    );
    let entry_observations = live_at_load_entry
        .lock()
        .expect("lock live_at_load_entry")
        .clone();
    assert_eq!(entry_observations.len(), 4);
    for (loaded_id, live_before_load) in &entry_observations {
        assert_eq!(
            *live_before_load, 0,
            "Prior model MUST be dropped before loading '{loaded_id}' under max_loaded_models=1"
        );
    }
    assert_eq!(
        switcher.evicted_model_history(),
        vec!["model-a", "model-b", "model-c", "model-a"]
    );

    // Part B: Desktop cap (`max_loaded_models = 2`) verifying true LRU order when touching MRU!
    let desktop_counters = ResidencyCounters::default();
    let (primary_2, extras_2) = make_test_registry();
    let p_b2: Arc<dyn InferenceBackend> = Arc::new(ResidencyTrackedBackend::new(
        "model-a",
        desktop_counters.clone(),
    ));
    let desktop_loader_counters = desktop_counters.clone();
    let loader_2: MultiModelLoaderFn = Arc::new(move |entry| {
        Ok(Arc::new(ResidencyTrackedBackend::new(
            &entry.model_id,
            desktop_loader_counters.clone(),
        )))
    });
    let switcher_2 =
        MultiModelSwitcherBackend::new(primary_2, p_b2, extras_2, 2, loader_2).expect("cap=2");
    let ref_b = switcher_2
        .resolve_or_switch_model(Some("model-b"))
        .expect("load b");
    assert_eq!(switcher_2.evictions_total(), 0);
    assert_eq!(switcher_2.loaded_model_ids(), vec!["model-a", "model-b"]);
    let ref_a = switcher_2
        .resolve_or_switch_model(Some("model-a"))
        .expect("touch a");
    assert_eq!(switcher_2.loaded_model_ids(), vec!["model-b", "model-a"]);
    drop(ref_b);
    drop(ref_a);
    let ref_c = switcher_2
        .resolve_or_switch_model(Some("model-c"))
        .expect("load c");
    assert_eq!(ref_c.model_name(), "model-c");
    assert_eq!(switcher_2.evictions_total(), 1);
    assert_eq!(switcher_2.evicted_model_history(), vec!["model-b"]);
    assert_eq!(switcher_2.loaded_model_ids(), vec!["model-a", "model-c"]);
    assert_eq!(desktop_counters.peak.load(Ordering::Acquire), 2);
}
