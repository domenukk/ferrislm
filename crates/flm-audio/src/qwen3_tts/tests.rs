//! Unit tests for `Qwen3TtsCodecDecoder` (`16` quantizers: `1` semantic `4096` + `15` acoustic
//! `2048`, `upsample_rates=[8,5,4,3]` -> `1920` samples/frame at `24 kHz`).

#![cfg(test)]

use super::*;

#[test]
fn test_qwen3_tts_config_constants_and_upsample_product() {
    let prod = Qwen3TtsConfig::custom_voice_1_7b();
    assert_eq!(prod.num_quantizers, QWEN3_TTS_NUM_QUANTIZERS);
    assert_eq!(
        prod.codebook_size_for_quantizer(0),
        QWEN3_TTS_SEMANTIC_CODEBOOK_SIZE
    );
    assert_eq!(
        prod.codebook_size_for_quantizer(1),
        QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE
    );
    assert_eq!(
        prod.codebook_size_for_quantizer(15),
        QWEN3_TTS_ACOUSTIC_CODEBOOK_SIZE
    );
    assert_eq!(prod.latent_dim, QWEN3_TTS_LATENT_DIM);
    assert_eq!(prod.frame_samples(), QWEN3_TTS_FRAME_SAMPLES);
    assert_eq!(prod.sample_rate_hz, QWEN3_TTS_SAMPLE_RATE_HZ);
}

#[test]
fn test_qwen3_tts_decoder_synthesizes_non_silent_24khz_wav_and_validates_codebooks() {
    let decoder = Qwen3TtsCodecDecoder::from_deterministic_weights(Qwen3TtsConfig::test_fixture())
        .expect("build Qwen3TtsCodecDecoder");

    // Semantic token 3999 is valid for quantizer 0 (4096) while acoustic tokens lie in 0..2048.
    let frames = vec![
        vec![
            3999, 12, 45, 88, 120, 300, 512, 700, 901, 1100, 1400, 1750, 1900, 1950, 2000, 2047,
        ],
        vec![
            512, 2040, 1800, 1500, 1200, 900, 600, 300, 150, 75, 40, 20, 10, 5, 2, 1,
        ],
    ];
    let pcm = decoder.decode_frames_to_pcm(&frames).expect("decode pcm");
    assert_eq!(pcm.len(), 2 * QWEN3_TTS_FRAME_SAMPLES);
    assert!(
        pcm.iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    let rms = (pcm.iter().map(|&x| x * x).sum::<f32>()
        / f32::from(u16::try_from(pcm.len()).expect("len")))
    .sqrt();
    assert!(
        rms > 0.01,
        "Qwen3Tts waveform must be non-silent (rms={rms})"
    );

    let wav = decoder.decode_frames_to_wav(&frames).expect("decode wav");
    assert!(wav.starts_with(b"RIFF"));
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + pcm.len() * 2);

    // Out-of-range acoustic token (2048 >= 2048) must fail loudly!
    let bad_frames = vec![vec![100, 2048]];
    assert!(decoder.decode_frames_to_pcm(&bad_frames).is_err());

    // Gate R: distinct token frames must produce distinct waveforms.
    let alt_frames = vec![
        vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
        ],
        vec![
            160, 150, 140, 130, 120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10,
        ],
    ];
    let alt_pcm = decoder
        .decode_frames_to_pcm(&alt_frames)
        .expect("decode alt pcm");
    let max_diff = pcm
        .iter()
        .zip(alt_pcm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "Gate R: distinct RVQ frames must yield distinct waveforms (max_diff={max_diff})"
    );
}

#[test]
fn test_qwen3_tts_safetensors_dir_roundtrip_and_loud_errors() {
    let dir = std::env::temp_dir().join(format!("flm_qwen3_tts_st_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let mut cfg = Qwen3TtsConfig::test_fixture();
    cfg.semantic_codebook_size = 64;
    cfg.acoustic_codebook_size = 32;
    cfg.latent_dim = 16;

    let orig = Qwen3TtsCodecDecoder::from_deterministic_weights(cfg).expect("build orig");
    orig.save_safetensors(dir.join("model.safetensors"))
        .expect("save qwen3_tts safetensors");

    let loaded =
        Qwen3TtsCodecDecoder::from_safetensors_dir(&dir, cfg).expect("load qwen3_tts from dir");
    let frames = vec![vec![
        12, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    ]];
    assert_eq!(
        orig.decode_frames_to_pcm(&frames).expect("orig pcm"),
        loaded.decode_frames_to_pcm(&frames).expect("loaded pcm")
    );

    // Shape mismatch must fail loudly.
    let mut wrong_cfg = cfg;
    wrong_cfg.latent_dim = 32;
    let shape_err = Qwen3TtsCodecDecoder::from_safetensors_dir(&dir, wrong_cfg)
        .expect_err("latent_dim mismatch must fail loudly");
    assert!(shape_err.to_string().contains("shape"));

    // Missing tensor must fail loudly.
    let empty_file = dir.join("incomplete.safetensors");
    crate::tensors::write_f32_tensors_to_file(
        &empty_file,
        &[("dummy.weight".to_owned(), vec![4], &[1.0_f32; 4])],
    )
    .expect("write dummy safetensors");
    let missing_err = Qwen3TtsCodecDecoder::from_safetensors_dir(&empty_file, cfg)
        .expect_err("missing tensor must fail loudly");
    assert!(missing_err.to_string().contains("missing"));

    if let Err(err) = std::fs::remove_dir_all(&dir) {
        tracing::debug!(error = %err, "cleanup temp dir");
    }
}
