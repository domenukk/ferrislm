// verification-level: V5
//! End-to-end Gate R + real-checkpoint verification suite for Track `L209.A`:
//! 1. Unified `flm-tokenizer::multimodal_plan` inline marker substitution, model-aware delimiter
//!    placement strictly before `<|im_start|>assistant\n`, and dynamic-compatible default grids.
//! 2. Fail-loud `TokenEvent::Failed(RuntimeError::Engine(_))` when `LocalBackend` receives media
//!    on a text-only model or with missing/unregistered payload bytes.
//! 3. Real-checkpoint `LocalBackend` (CPU) vision discrimination (`red.png` -> `"red"`,
//!    `blue.png` -> `"blue"`) on `models/qwen3.5-0.8b`.
//! 4. Real-checkpoint `LocalBackend` (CPU) audio transcription (`dummy-message.wav` ~4.5s ->
//!    `"speech dispatcher"` / `"output module"`) on `models/gemma-4-e2b-it-4bit`.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{Message, Role};
use flm_common::Result;
use flm_engine::Engine;
use flm_model::{ModelConfig, encode_wav_pcm16_mono, vision::image_gen::encode_rgb_f32_to_png};
use flm_runtime::{
    GenerateRequest, LocalBackend, RuntimeError, RuntimeOptions, SessionId, TokenEvent,
    render_prompt_once,
};
use flm_tokenizer::{
    BpeTokenizer, MediaGrid, MediaKind, MediaRef,
    multimodal_plan::{DEFAULT_AUDIO_GRID, DEFAULT_IMAGE_GRID, DEFAULT_VIDEO_GRID},
};

const REAL_SPEECH_WAV_PATH: &str = "/usr/share/sounds/speech-dispatcher/dummy-message.wav";
const QWEN35_DIR_REL: &str = "models/qwen3.5-0.8b";
const GEMMA4_E2B_DIR_REL: &str = "models/gemma-4-e2b-it-4bit";
const SPEECH_SLICE_MAX_SECS_TENTHS: usize = 45;
const TENTHS_PER_SEC: usize = 10;
const TEST_IMAGE_SIZE: u32 = 128;

const LEGACY_BROKEN_IMAGE_GRID: MediaGrid = MediaGrid::new(1, 2, 2);
const LEGACY_BROKEN_AUDIO_GRID: MediaGrid = MediaGrid::new(1, 1, 4);

const MOCK_VISION_START_ID: u32 = 256;
const MOCK_VISION_END_ID: u32 = 257;
const MOCK_IMAGE_PAD_ID: u32 = 258;
const MOCK_IM_START_ID: u32 = 259;
const MOCK_IM_END_ID: u32 = 260;
const MOCK_ENDOFTEXT_ID: u32 = 261;
const MOCK_VOCAB_SIZE: usize = 320;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn solid_color_png(r: f32, g: f32, b: f32, size: u32) -> Result<Vec<u8>> {
    let edge_len = usize::try_from(size).map_err(|err| {
        flm_common::Error::Config(format!("PNG dimension {size} overflows usize: {err}"))
    })?;
    let px_count = edge_len.checked_mul(edge_len).ok_or_else(|| {
        flm_common::Error::Config(format!("PNG pixel count {size}x{size} overflows usize"))
    })?;
    let rgb_len = px_count.checked_mul(3).ok_or_else(|| {
        flm_common::Error::Config(format!(
            "PNG RGB buffer length for {size}x{size} overflows usize"
        ))
    })?;
    let mut rgb = Vec::with_capacity(rgb_len);
    for _ in 0..px_count {
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    encode_rgb_f32_to_png(&rgb, size, size)
}

fn collect_local_backend_turn(
    backend: &LocalBackend,
    req: GenerateRequest,
) -> std::result::Result<String, RuntimeError> {
    let mut handle = backend.submit(req)?;
    let mut text_out = String::new();
    while let Some(ev) = handle.blocking_recv() {
        match ev {
            TokenEvent::Delta { text, .. } | TokenEvent::Token(text) => text_out.push_str(&text),
            TokenEvent::Failed(err) => return Err(err),
            TokenEvent::Done { .. } => break,
            _ => {}
        }
    }
    Ok(text_out)
}

fn build_mock_qwen_vl_tokenizer() -> Result<Arc<BpeTokenizer>> {
    let b2u = flm_tokenizer::bpe_constants::bytes_to_unicode();
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(MOCK_VOCAB_SIZE);
    for (byte_idx, ch) in b2u.into_iter().enumerate() {
        let id = u32::try_from(byte_idx)
            .map_err(|err| flm_common::Error::Config(format!("byte token id overflow: {err}")))?;
        vocab.insert(ch.to_string(), id);
    }
    vocab.insert("<|vision_start|>".to_owned(), MOCK_VISION_START_ID);
    vocab.insert("<|vision_end|>".to_owned(), MOCK_VISION_END_ID);
    vocab.insert("<|image_pad|>".to_owned(), MOCK_IMAGE_PAD_ID);
    vocab.insert("<|im_start|>".to_owned(), MOCK_IM_START_ID);
    vocab.insert("<|im_end|>".to_owned(), MOCK_IM_END_ID);
    vocab.insert("<|endoftext|>".to_owned(), MOCK_ENDOFTEXT_ID);
    Ok(Arc::new(BpeTokenizer::from_vocab(
        vocab,
        Some(MOCK_ENDOFTEXT_ID),
        None,
    )))
}

#[test]
fn test_l209_render_prompt_once_inline_markers_delimiters_and_grids() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(flm_common::Error::Io)?;
    let cfg_json = format!(
        r#"{{"model_type":"qwen3_5","vision_start_token_id":{MOCK_VISION_START_ID},"vision_end_token_id":{MOCK_VISION_END_ID},"image_token_id":{MOCK_IMAGE_PAD_ID}}}"#
    );
    std::fs::write(tmp.path().join("config.json"), cfg_json).map_err(flm_common::Error::Io)?;

    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: MOCK_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.model_type = Some("qwen3_5".to_owned());
    let model = flm_model::Model::zeros(flm_engine::create_cpu_device(), &config)
        .with_model_dir(tmp.path().to_path_buf());
    let tokenizer = build_mock_qwen_vl_tokenizer()?;
    let engine = Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?
    .with_force_cpu(true);

    let img_bytes = solid_color_png(1.0, -1.0, -1.0, 16)?;
    let img_ref = MediaRef::from_bytes(&img_bytes);
    let wav_bytes = encode_wav_pcm16_mono(&[0.0_f32; 3200], 16_000)?;
    let aud_ref = MediaRef::from_bytes(&wav_bytes);

    let req = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Image: red.png (image/png, sha256={})] What color? \
                 <attachment name=\"voice.wav\" mime_type=\"audio/wav\" hash=\"{}\" />",
                img_ref.to_hex(),
                aud_ref.to_hex(),
            ),
        )],
        enable_thinking: Some(false),
        greedy: true,
        max_tokens: Some(8),
        ..GenerateRequest::default()
    };

    let rendered = render_prompt_once(&engine, &req).map_err(flm_common::Error::Config)?;
    assert!(
        !rendered.text.contains("[Image:")
            && !rendered.text.contains("sha256=")
            && !rendered.text.contains("<attachment "),
        "inline media markers must be replaced before chat template rendering: {:?}",
        rendered.text
    );
    let plan = rendered.multimodal_plan.ok_or_else(|| {
        flm_common::Error::Config("expected Some(multimodal_plan) for inline media request".into())
    })?;
    plan.validate()?;

    assert_eq!(plan.media().len(), 2);
    let img_slot = plan
        .media()
        .first()
        .ok_or_else(|| flm_common::Error::Config("missing image slot".to_owned()))?;
    let aud_slot = plan
        .media()
        .get(1)
        .ok_or_else(|| flm_common::Error::Config("missing audio slot".to_owned()))?;
    assert_eq!(img_slot.kind, MediaKind::Image);
    assert_eq!(img_slot.grid, DEFAULT_IMAGE_GRID);
    assert_ne!(img_slot.grid, LEGACY_BROKEN_IMAGE_GRID);
    assert_eq!(aud_slot.kind, MediaKind::Audio);
    assert_eq!(aud_slot.grid, DEFAULT_AUDIO_GRID);
    assert_ne!(aud_slot.grid, LEGACY_BROKEN_AUDIO_GRID);
    assert_ne!(DEFAULT_VIDEO_GRID, LEGACY_BROKEN_IMAGE_GRID);
    assert_eq!(
        img_slot.resolve_payload_bytes().as_deref(),
        Some(img_bytes.as_slice())
    );
    assert_eq!(
        aud_slot.resolve_payload_bytes().as_deref(),
        Some(wav_bytes.as_slice())
    );

    // Verify `<|vision_start|>` and `<|vision_end|>` are placed strictly BEFORE the final
    // `<|im_start|>assistant` header (the last `<|im_start|>` in the sequence).
    let flat = plan.flatten_tokens();
    let first_vs = flat.iter().position(|&t| t == MOCK_VISION_START_ID);
    let last_ve = flat.iter().rposition(|&t| t == MOCK_VISION_END_ID);
    let last_im_start = flat.iter().rposition(|&t| t == MOCK_IM_START_ID);
    assert!(
        first_vs.is_some() && last_ve.is_some() && last_im_start.is_some(),
        "missing expected boundary tokens in flat plan: {flat:?}"
    );
    assert!(
        first_vs < last_ve && last_ve < last_im_start,
        "media boundary delimiters ({first_vs:?}..{last_ve:?}) must precede <|im_start|>assistant ({last_im_start:?})"
    );
    Ok(())
}

#[test]
fn test_l209_local_backend_fails_loudly_on_text_only_model_or_missing_bytes() -> Result<()> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: MOCK_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.model_type = Some("qwen3_5".to_owned());
    let model = flm_model::Model::zeros(flm_engine::create_cpu_device(), &config);
    assert!(
        !model.has_vision() && !model.has_audio(),
        "test fixture model must be strictly text-only"
    );
    let tokenizer = build_mock_qwen_vl_tokenizer()?;
    let engine = Arc::new(
        Engine::new(
            Arc::new(model),
            tokenizer,
            flm_common::GenerationConfig::default(),
        )?
        .with_force_cpu(true),
    );
    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    // 1. Registered image on text-only model must fail loudly (never silently drop media!).
    let img_bytes = solid_color_png(1.0, -1.0, -1.0, 16)?;
    let img_ref = MediaRef::from_bytes(&img_bytes);
    let unsupported_req = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Image: red.png (image/png, sha256={})] Describe",
                img_ref.to_hex()
            ),
        )],
        session_id: Some(SessionId::new("l209-text-only-img")),
        greedy: true,
        max_tokens: Some(4),
        ..GenerateRequest::default()
    };
    let unsupported_outcome = collect_local_backend_turn(&backend, unsupported_req);
    assert!(
        matches!(unsupported_outcome, Err(RuntimeError::Engine(ref msg)) if msg.contains("does not support attached image")),
        "text-only model must fail loudly on [Image:...], got: {unsupported_outcome:?}"
    );

    // 2. Unregistered sha256 with no payload bytes must fail loudly!
    let missing_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let missing_req = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!("[Image: missing.png (image/png, sha256={missing_hex})] Describe"),
        )],
        session_id: Some(SessionId::new("l209-missing-bytes")),
        greedy: true,
        max_tokens: Some(4),
        ..GenerateRequest::default()
    };
    let missing_outcome = collect_local_backend_turn(&backend, missing_req);
    assert!(
        matches!(missing_outcome, Err(RuntimeError::Engine(ref msg)) if msg.contains("no registered payload bytes")),
        "missing payload bytes must fail loudly, got: {missing_outcome:?}"
    );

    // 3. `prefill_attached_media_slots_if_any` must also propagate Err loudly instead of swallowing (`P1-3`).
    let mut direct_session = backend
        .engine()
        .create_session()
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let mut direct_logits = vec![0.0_f32; backend.engine().model.config.vocab_size];
    let direct_res = flm_runtime::worker::chat_conv::prefill_attached_media_slots_if_any(
        &backend.engine(),
        &[Message::new(
            Role::User,
            format!(
                "[Image: red.png (image/png, sha256={})] Describe",
                img_ref.to_hex()
            ),
        )],
        &mut direct_session,
        &mut direct_logits,
    );
    assert!(
        direct_res.is_err(),
        "prefill_attached_media_slots_if_any must fail loudly on text-only model, got: {direct_res:?}"
    );

    // 4. Turn-2 multimodal validation failure on a pinned session must roll back cleanly to
    //    Turn 1's cached KV state instead of wiping it (`P1-3`).
    let pinned_sid = SessionId::new("l209-turn2-rollback");
    let turn1_req = GenerateRequest {
        messages: vec![Message::new(Role::User, "Hello pinned session")],
        session_id: Some(pinned_sid.clone()),
        greedy: true,
        max_tokens: Some(0),
        ..GenerateRequest::default()
    };
    let first_turn_outcome = collect_local_backend_turn(&backend, turn1_req);
    assert!(
        first_turn_outcome.is_ok(),
        "Turn 1 text prefill should succeed: {first_turn_outcome:?}"
    );
    let anchor_before = backend.snapshot_anchor(&pinned_sid);
    assert!(
        anchor_before.is_some(),
        "Turn 1 must populate a cached session anchor before Turn 2"
    );
    let step_before = anchor_before.as_ref().map(|a| a.token_history.len());

    let turn2_bad_mm = GenerateRequest {
        messages: vec![
            Message::new(Role::User, "Hello pinned session"),
            Message::new(
                Role::User,
                format!("[Image: missing.png (image/png, sha256={missing_hex})] Fail"),
            ),
        ],
        session_id: Some(pinned_sid.clone()),
        greedy: true,
        max_tokens: Some(4),
        ..GenerateRequest::default()
    };
    let rollback_turn_outcome = collect_local_backend_turn(&backend, turn2_bad_mm);
    assert!(
        matches!(rollback_turn_outcome, Err(RuntimeError::Engine(ref msg)) if msg.contains("no registered payload bytes")),
        "Turn 2 invalid media must fail loudly, got: {rollback_turn_outcome:?}"
    );
    let anchor_after = backend.snapshot_anchor(&pinned_sid);
    assert_eq!(
        anchor_after.as_ref().map(|a| a.token_history.len()),
        step_before,
        "Turn-2 validation failure must preserve Turn 1's valid cached KV state via rollback"
    );

    backend.shutdown();
    Ok(())
}

#[test]
fn test_l209_real_qwen3_5_0_8b_local_backend_red_and_blue_images() -> Result<()> {
    let dir = repo_root().join(QWEN35_DIR_REL);
    if !dir.join("model.safetensors").is_file() || !dir.join("tokenizer.json").is_file() {
        return Ok(());
    }
    let engine =
        Arc::new(Engine::load(flm_engine::create_cpu_device(), &dir)?.with_force_cpu(true));
    let backend = LocalBackend::from_engine(Arc::clone(&engine), RuntimeOptions::default())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let red_png = solid_color_png(1.0, -1.0, -1.0, TEST_IMAGE_SIZE)?;
    let blue_png = solid_color_png(-1.0, -1.0, 1.0, TEST_IMAGE_SIZE)?;
    let red_ref = MediaRef::from_bytes(&red_png);
    let blue_ref = MediaRef::from_bytes(&blue_png);

    let stop_tokens = engine.tokenizer.eos_token_ids().to_vec();
    let red_request = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Image: red.png (image/png, sha256={})] What single color is this solid image? Reply with one word.",
                red_ref.to_hex()
            ),
        )],
        session_id: Some(SessionId::new("l209-qwen35-red")),
        enable_thinking: Some(false),
        greedy: true,
        temperature: 0.0,
        max_tokens: Some(16),
        stop_tokens: stop_tokens.clone(),
        ..GenerateRequest::default()
    };
    let blue_request = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Image: blue.png (image/png, sha256={})] What single color is this solid image? Reply with one word.",
                blue_ref.to_hex()
            ),
        )],
        session_id: Some(SessionId::new("l209-qwen35-blue")),
        enable_thinking: Some(false),
        greedy: true,
        temperature: 0.0,
        max_tokens: Some(16),
        stop_tokens,
        ..GenerateRequest::default()
    };

    let red_ans = collect_local_backend_turn(&backend, red_request)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let blue_ans = collect_local_backend_turn(&backend, blue_request)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    backend.shutdown();

    let red_lc = red_ans.to_ascii_lowercase();
    let blue_lc = blue_ans.to_ascii_lowercase();
    assert!(
        red_lc.contains("red"),
        "Qwen3.5-0.8B LocalBackend must identify solid red PNG as 'red', got: {red_ans:?}"
    );
    assert!(
        blue_lc.contains("blue"),
        "Qwen3.5-0.8B LocalBackend must identify solid blue PNG as 'blue', got: {blue_ans:?}"
    );
    Ok(())
}

#[test]
fn test_l209_real_gemma4_e2b_local_backend_speech_audio_transcription() -> Result<()> {
    let dir = repo_root().join(GEMMA4_E2B_DIR_REL);
    let wav_path = Path::new(REAL_SPEECH_WAV_PATH);
    if !dir.join("model.safetensors").is_file()
        || !dir.join("tokenizer.json").is_file()
        || !wav_path.is_file()
    {
        return Ok(());
    }

    let raw_wav = std::fs::read(wav_path).map_err(flm_common::Error::Io)?;
    let decoded = flm_tokenizer::audio::decode_wav_or_pcm(&raw_wav)?;
    let sr = usize::try_from(decoded.sample_rate).map_err(|err| {
        flm_common::Error::Config(format!(
            "WAV sample rate {} overflows usize: {err}",
            decoded.sample_rate
        ))
    })?;
    let max_samples = sr
        .saturating_mul(SPEECH_SLICE_MAX_SECS_TENTHS)
        .div_euclid(TENTHS_PER_SEC);
    let slice_end = decoded.samples.len().min(max_samples);
    let sample_slice = decoded.samples.get(..slice_end).unwrap_or(&decoded.samples);
    let clip_wav = encode_wav_pcm16_mono(sample_slice, decoded.sample_rate)?;
    let audio_ref = MediaRef::from_bytes(&clip_wav);

    let engine =
        Arc::new(Engine::load(flm_engine::create_cpu_device(), &dir)?.with_force_cpu(true));
    let backend = LocalBackend::from_engine(Arc::clone(&engine), RuntimeOptions::default())
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let req = GenerateRequest {
        messages: vec![Message::new(
            Role::User,
            format!(
                "[Audio: speech.wav (audio/wav, sha256={})] Transcribe the spoken English in this audio.",
                audio_ref.to_hex()
            ),
        )],
        session_id: Some(SessionId::new("l209-gemma4-speech")),
        enable_thinking: Some(false),
        greedy: true,
        temperature: 0.0,
        max_tokens: Some(32),
        stop_tokens: engine.tokenizer.eos_token_ids().to_vec(),
        ..GenerateRequest::default()
    };

    let transcript = collect_local_backend_turn(&backend, req)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    backend.shutdown();

    let lc = transcript.to_ascii_lowercase();
    assert!(
        lc.contains("speech")
            || lc.contains("dispatcher")
            || lc.contains("output")
            || lc.contains("module"),
        "Gemma-4 E2B LocalBackend must transcribe speech-dispatcher audio, got: {transcript:?}"
    );
    Ok(())
}
