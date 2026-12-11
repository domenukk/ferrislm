// verification-level: V5
#![forbid(unsafe_code)]
//! True acceptance tests for `L105.C.1`:
//! 1. Text-only models without `vision_tower` / `audio_tower` weights fail loudly (`Err(flm_common::Error::Config)`)
//!    and never fabricate weights from `word_embeddings`.
//! 2. Real `models/gemma-4-e4b/model.safetensors` `vision_tower.*` + `embed_vision.*` and
//!    `audio_tower.*` + `embed_audio.*` weights load cleanly, have zero coupling to `word_embeddings`,
//!    preserve spatial patch locality (`16x16`), and discriminate real JPEG images and distinct audio frequencies.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_model::{
    ModelConfig,
    loader::{
        dummy::make_dummy_model,
        layers::{
            load_checkpoint_audio_encoder_if_present, load_checkpoint_vision_projector_if_present,
        },
    },
    modules::linear::QuantBuffer,
};
use flm_ops::CpuDevice;
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

const REL_PATH_GEMMA4_SAFETENSORS: &str = "models/gemma-4-e4b/model.safetensors";
const REL_PATH_EDGE0_SAMPLE_JPG: &str = "models/edge0-8b/20260908-223115.jpg";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

fn build_wav_16khz(freq_hz: f32, num_samples: usize) -> Vec<u8> {
    let data_bytes = num_samples * 2;
    let riff_size = u32::try_from(36 + data_bytes).expect("riff_size fits in u32");
    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&32_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    let data_bytes_u32 = u32::try_from(data_bytes).expect("data_bytes fits in u32");
    wav.extend_from_slice(&data_bytes_u32.to_le_bytes());
    for idx in 0..num_samples {
        let idx_u16 = u16::try_from(idx).expect("sample index fits in u16");
        let t = f32::from(idx_u16) / 16_000.0;
        let unit = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * (18_000.0 / 32_768.0);
        let pcm = flm_model::modules::pocket_tts::quantize_pcm16_sample(unit);
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

#[test]
fn test_text_only_model_rejects_vision_and_audio_without_fabrication() {
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = make_dummy_model(dev, &cfg);
    // Populate non-zero word_embeddings to prove ensure_vision_projector / ensure_audio_encoder
    // never fall back to dequantizing word_embeddings.
    model.word_embeddings.w_q = QuantBuffer::from(vec![
        0x1234_5678_u32;
        model.word_embeddings.w_q.as_slice().len()
    ]);

    let vision_err = model
        .encode_image_rgb(&vec![0.5_f32; 28 * 28 * 3], 28, 28, 2, 2)
        .expect_err("text-only model without vision_tower must fail loudly");
    assert!(
        vision_err
            .to_string()
            .contains("no vision_tower / embed_vision weights"),
        "unexpected error: {vision_err}"
    );

    let audio_err = model
        .encode_audio_bytes(&build_wav_16khz(440.0, 1600), 4)
        .expect_err("text-only model without audio_tower must fail loudly");
    assert!(
        audio_err
            .to_string()
            .contains("no audio_tower / embed_audio weights"),
        "unexpected error: {audio_err}"
    );
}

#[test]
fn test_real_gemma4_safetensors_vision_and_audio_tower_weights_and_zero_word_embedding_coupling() {
    let gemma4_path = repo_root().join(REL_PATH_GEMMA4_SAFETENSORS);
    let jpg_path = repo_root().join(REL_PATH_EDGE0_SAMPLE_JPG);
    if !gemma4_path.is_file() || !jpg_path.is_file() {
        return;
    }
    let st = Arc::new(
        SafeTensors::open(&gemma4_path).expect("SafeTensors::open on gemma-4-e4b must succeed"),
    );

    let hidden_size = 2560usize;
    let quant_gs = 64usize;

    let vision_proj = load_checkpoint_vision_projector_if_present(&st, hidden_size, quant_gs)
        .expect("vision tower load must succeed")
        .expect("gemma-4-e4b must contain vision_tower + embed_vision");
    assert_eq!(vision_proj.patch_size, 16);
    assert_eq!(vision_proj.hidden_size, hidden_size);
    assert_eq!(vision_proj.weights.len(), hidden_size * 16 * 16 * 3);
    assert!(vision_proj.weights.iter().all(|v| v.is_finite()));
    assert!(vision_proj.weights.iter().any(|&v| v.abs() > 1e-4));

    let audio_enc = load_checkpoint_audio_encoder_if_present(&st, hidden_size, quant_gs)
        .expect("audio tower load must succeed")
        .expect("gemma-4-e4b must contain audio_tower + embed_audio");
    assert_eq!(audio_enc.projector.hidden_size, hidden_size);
    assert!(audio_enc.projector.weights.iter().all(|v| v.is_finite()));
    assert!(audio_enc.projector.weights.iter().any(|&v| v.abs() > 1e-4));

    // Attach real gemma-4-e4b multimodal towers to a compact Model with hidden_size = 2560
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("config");
    cfg.hidden_size = hidden_size;
    cfg.num_hidden_layers = 1;
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = make_dummy_model(dev, &cfg)
        .with_vision_projector(vision_proj)
        .with_audio_encoder(audio_enc);

    // 1. Prove ZERO coupling to word_embeddings:
    let jpg_bytes = std::fs::read(&jpg_path).expect("read real jpg fixture");
    let wav_low = build_wav_16khz(220.0, 4800);
    let wav_high = build_wav_16khz(3520.0, 4800);

    let img_emb_before = model
        .encode_image_bytes(&jpg_bytes, 2, 2)
        .expect("encode real jpg before word_embeddings mutation");
    let aud_emb_before = model
        .encode_audio_bytes(&wav_low, 4)
        .expect("encode wav_low before word_embeddings mutation");

    // Mutate word_embeddings completely
    model.word_embeddings.w_q = QuantBuffer::from(vec![
        0xFFFF_FFFF_u32;
        model.word_embeddings.w_q.as_slice().len()
    ]);
    let img_emb_after = model
        .encode_image_bytes(&jpg_bytes, 2, 2)
        .expect("encode real jpg after word_embeddings mutation");
    let aud_emb_after = model
        .encode_audio_bytes(&wav_low, 4)
        .expect("encode wav_low after word_embeddings mutation");

    assert_eq!(
        img_emb_before, img_emb_after,
        "Vision embeddings MUST be 100% independent of text word_embeddings"
    );
    assert_eq!(
        aud_emb_before, aud_emb_after,
        "Audio embeddings MUST be 100% independent of text word_embeddings"
    );

    // 2. Prove spatial patch locality and visual discrimination on 32x32 (2x2 patches of 16x16):
    let canvas_a = vec![-0.8_f32; 32 * 32 * 3];
    let mut canvas_b = canvas_a.clone();
    // Perturb ONLY top-left 16x16 patch (y in 0..16, x in 0..16)
    for y in 0..16 {
        for x in 0..16 {
            let idx = (y * 32 + x) * 3;
            canvas_b[idx] = 0.95;
            canvas_b[idx + 1] = -0.25;
            canvas_b[idx + 2] = 0.75;
        }
    }
    let emb_a = model
        .encode_image_rgb(&canvas_a, 32, 32, 2, 2)
        .expect("encode canvas_a");
    let emb_b = model
        .encode_image_rgb(&canvas_b, 32, 32, 2, 2)
        .expect("encode canvas_b");
    let patch0_dist = l2_distance(&emb_a[0..hidden_size], &emb_b[0..hidden_size]);
    let patch3_dist = l2_distance(
        &emb_a[3 * hidden_size..4 * hidden_size],
        &emb_b[3 * hidden_size..4 * hidden_size],
    );
    assert!(
        patch0_dist > 1.0,
        "Perturbed top-left 16x16 patch must change patch 0 embedding significantly (got l2={patch0_dist})"
    );
    assert!(
        patch3_dist < 1e-5,
        "Unmodified bottom-right 16x16 patch must remain invariant (got l2={patch3_dist})"
    );

    // 3. Prove acoustic frequency discrimination (220 Hz vs 3520 Hz) and non-zero embeddings:
    assert!(
        img_emb_before.iter().any(|&v| v.abs() > 1e-3),
        "Image embeddings must be non-zero"
    );
    assert!(
        aud_emb_before.iter().any(|&v| v.abs() > 1e-3),
        "Audio embeddings must be non-zero"
    );
    let aud_emb_high = model
        .encode_audio_bytes(&wav_high, 4)
        .expect("encode wav_high");
    assert!(
        aud_emb_high.iter().any(|&v| v.abs() > 1e-3),
        "High-frequency audio embeddings must be non-zero"
    );
    let audio_l2 = l2_distance(&aud_emb_before, &aud_emb_high);
    let audio_cos = cosine_similarity(&aud_emb_before, &aud_emb_high);
    assert!(
        audio_l2 > 0.5 && aud_emb_before != aud_emb_high,
        "Real gemma-4-e4b audio encoder must discriminate 220Hz vs 3520Hz waveforms (l2={audio_l2}, cos={audio_cos})"
    );
}

#[test]
fn test_model_load_safetensors_attaches_real_multimodal_towers() {
    let gemma4_path = repo_root().join(REL_PATH_GEMMA4_SAFETENSORS);
    if !gemma4_path.is_file() {
        return;
    }
    let st = Arc::new(
        SafeTensors::open(&gemma4_path).expect("SafeTensors::open on gemma-4-e4b must succeed"),
    );
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("config");
    cfg.hidden_size = 2560;
    cfg.num_hidden_layers = 1;
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = make_dummy_model(dev, &cfg)
        .load_multimodal_towers_if_present(&st, 64)
        .expect("load_multimodal_towers_if_present must succeed");

    assert!(
        model.ensure_vision_projector().is_ok(),
        "vision projector must be loaded and attached"
    );
    assert!(
        model.ensure_audio_encoder().is_ok(),
        "audio encoder must be loaded and attached"
    );
}

#[test]
fn test_encode_audio_bytes_rejects_malformed_audio_loudly() {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("config");
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = 1;
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = make_dummy_model(dev, &cfg);
    let err = model
        .encode_audio_bytes(b"RIFF\x00\x00\x00\x00WAVE_MISSING_DATA_CHUNK", 4)
        .expect_err("malformed WAV audio bytes must fail loudly without silent zero padding");
    assert!(
        err.to_string().contains("AudioMelFrontend"),
        "expected descriptive audio decode error, got: {err}"
    );
}
