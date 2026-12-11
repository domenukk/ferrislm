//! Unit tests for `LiquidCodecDecoder` (`FSQ([8,7,6,6])`, `2016` codes + EOS, `rustfft` iSTFT,
//! and `24 kHz` PCM WAV synthesis).

#![cfg(test)]

use super::*;

#[test]
fn test_fsq_8_7_6_6_exhaustive_roundtrip_and_bounds() {
    assert_eq!(
        fsq_codebook_size(&LIQUID_CODEC_FSQ_LEVELS).expect("fsq size"),
        LIQUID_CODEC_CODEBOOK_SIZE
    );
    for code in 0..u32::try_from(LIQUID_CODEC_CODEBOOK_SIZE).expect("u32 size") {
        let vec = dequantize_fsq_code(code, &LIQUID_CODEC_FSQ_LEVELS).expect("dequantize");
        assert_eq!(vec.len(), 4);
        assert!(vec.iter().all(|&v| (-1.0001..=1.0001).contains(&v)));
        let back = quantize_fsq_vector(&vec, &LIQUID_CODEC_FSQ_LEVELS).expect("quantize");
        assert_eq!(back, code, "FSQ roundtrip mismatch at code {code}");
    }
    assert!(dequantize_fsq_code(LIQUID_CODEC_EOS_CODE, &LIQUID_CODEC_FSQ_LEVELS).is_err());
}

#[test]
fn test_istft_hann_overlap_add_reconstructs_sine_wave() {
    let n_frames = 6usize;
    let total_samples = n_frames * LIQUID_CODEC_HOP_LENGTH;
    let freq_hz = 440.0_f32;
    let sr = 24_000.0_f32;
    let orig: Vec<f32> = (0..total_samples)
        .map(|i| {
            let t = f32::from(u16::try_from(i).expect("idx")) / sr;
            0.5_f32 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
        })
        .collect();

    let (stft, count) = stft_to_log_mag_unit_phase(
        &orig,
        LIQUID_CODEC_N_FFT,
        LIQUID_CODEC_HOP_LENGTH,
        LIQUID_CODEC_WIN_LENGTH,
    )
    .expect("stft");
    assert_eq!(count, n_frames);
    let recon = istft_log_mag_unit_phase(
        &stft,
        count,
        LIQUID_CODEC_N_FFT,
        LIQUID_CODEC_HOP_LENGTH,
        LIQUID_CODEC_WIN_LENGTH,
    )
    .expect("istft");
    assert_eq!(recon.len(), orig.len());

    // Interior region away from zero-padded boundary must closely reconstruct the 440 Hz sine.
    let mut sum_sq_err = 0.0_f32;
    let interior_start = 480usize;
    let interior_end = total_samples - 480;
    for idx in interior_start..interior_end {
        let diff = recon[idx] - orig[idx];
        sum_sq_err += diff * diff;
    }
    let rmse =
        (sum_sq_err / f32::from(u16::try_from(interior_end - interior_start).expect("len"))).sqrt();
    assert!(rmse < 0.03, "iSTFT Hann OLA RMSE too large: {rmse}");
}

#[test]
fn test_liquid_codec_decoder_synthesizes_non_silent_24khz_wav_and_respects_eos() {
    let decoder = LiquidCodecDecoder::from_deterministic_weights(LiquidCodecConfig::test_fixture())
        .expect("build LiquidCodecDecoder");

    let frames = vec![
        vec![12, 45, 88, 120, 300, 512, 700, 901, 1100, 1400, 1750, 2000],
        vec![
            200, 150, 410, 600, 820, 1024, 1280, 1500, 1600, 1800, 1900, 2015,
        ],
        vec![LIQUID_CODEC_EOS_CODE; LIQUID_CODEC_NUM_QUANTIZERS],
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ];
    let pcm = decoder.decode_frames_to_pcm(&frames).expect("decode pcm");
    // Must stop at EOS -> exactly 2 frames * 1920 = 3840 samples!
    assert_eq!(pcm.len(), 2 * LIQUID_CODEC_FRAME_SAMPLES);
    assert!(pcm.iter().all(|v| v.is_finite()));
    let rms = (pcm.iter().map(|&x| x * x).sum::<f32>()
        / f32::from(u16::try_from(pcm.len()).expect("len")))
    .sqrt();
    assert!(
        rms > 0.01,
        "LiquidCodec waveform must be non-silent (rms={rms})"
    );

    let wav = decoder.decode_frames_to_wav(&frames).expect("decode wav");
    assert!(wav.starts_with(b"RIFF"));
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + pcm.len() * 2);

    // Gate R: distinct codec tokens must produce distinct PCM waveforms.
    let alt_frames = vec![
        vec![
            1999, 1800, 1600, 1400, 1200, 1000, 800, 600, 400, 200, 100, 5,
        ],
        vec![5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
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
        "Gate R: distinct FSQ token frames must yield distinct waveforms (max_diff={max_diff})"
    );
}

#[test]
fn test_liquid_codec_safetensors_dir_roundtrip_and_loud_errors() {
    let dir = std::env::temp_dir().join(format!("flm_liquid_st_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let cfg = LiquidCodecConfig::test_fixture();
    let orig = LiquidCodecDecoder::from_deterministic_weights(cfg.clone()).expect("build orig");
    orig.save_safetensors(dir.join("model.safetensors"))
        .expect("save liquid safetensors");

    let loaded = LiquidCodecDecoder::from_safetensors_dir(&dir, cfg.clone())
        .expect("load liquid from safetensors dir");
    let frames = vec![vec![
        7, 19, 42, 88, 120, 250, 500, 750, 1000, 1250, 1500, 1750,
    ]];
    assert_eq!(
        orig.decode_frames_to_pcm(&frames).expect("orig pcm"),
        loaded.decode_frames_to_pcm(&frames).expect("loaded pcm")
    );

    // Shape mismatch must fail loudly.
    let mut wrong_cfg = cfg;
    wrong_cfg.hidden_dim = 64;
    let shape_err = LiquidCodecDecoder::from_safetensors_dir(&dir, wrong_cfg)
        .expect_err("hidden_dim mismatch must fail loudly");
    assert!(shape_err.to_string().contains("shape"));

    // Missing tensor must fail loudly.
    let empty_file = dir.join("incomplete.safetensors");
    crate::tensors::write_f32_tensors_to_file(
        &empty_file,
        &[("dummy.weight".to_owned(), vec![4], &[1.0_f32; 4])],
    )
    .expect("write dummy safetensors");
    let missing_err =
        LiquidCodecDecoder::from_safetensors_dir(&empty_file, LiquidCodecConfig::test_fixture())
            .expect_err("missing tensor must fail loudly");
    assert!(missing_err.to_string().contains("missing"));

    if let Err(err) = std::fs::remove_dir_all(&dir) {
        tracing::debug!(error = %err, "cleanup temp dir");
    }
}
