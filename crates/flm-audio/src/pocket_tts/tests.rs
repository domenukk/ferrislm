use super::*;

#[test]
fn test_quantize_pcm16_and_encode_wav_header() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    assert_eq!(quantize_pcm16_sample(0.0), 0);
    assert_eq!(quantize_pcm16_sample(f32::NAN), 0);
    assert_eq!(quantize_pcm16_sample(f32::INFINITY), 0);
    assert_eq!(quantize_pcm16_sample(1.0), 32_112);
    assert_eq!(quantize_pcm16_sample(-1.0), -32_112);
    assert_eq!(quantize_pcm16_scaled(0.5, 14_000.0), 7_000);
    assert_eq!(quantize_pcm16_scaled(-0.5, 14_000.0), -7_000);

    let wav = encode_wav_pcm16_mono(&[0.0, 0.5, -0.5], 24_000)?;
    assert_eq!(wav.len(), 44 + 6);
    assert_eq!(wav.get(0..4), Some(b"RIFF".as_slice()));
    assert_eq!(wav.get(8..16), Some(b"WAVEfmt ".as_slice()));
    assert_eq!(wav.get(36..40), Some(b"data".as_slice()));
    assert_eq!(wav.get(40..44), Some(6_u32.to_le_bytes().as_slice()));
    Ok(())
}

#[test]
fn test_pocket_tts_load_from_bytes_rejects_invalid_payloads() {
    assert!(PocketTtsModel::load_from_bytes(b"not_safetensors", b"{}", &[]).is_err());
}

/// Opt-in gate for tests that load the real `models/pocket-tts` checkpoint.
const ENV_TEST_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
const REAL_WEIGHTS_OPT_IN: &str = "1";

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_pocket_tts_offline_synthesis_real_checkpoint()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    if std::env::var(ENV_TEST_REAL_WEIGHTS).as_deref() != Ok(REAL_WEIGHTS_OPT_IN) {
        return Ok(());
    }
    let model = PocketTtsModel::global_or_load_default()
        .ok_or("PocketTTS model should be present in models/pocket-tts")?;
    let pcm = model.synthesize("Walking through the neon rain", "alba");
    assert!(
        pcm.len() > 12_000,
        "Expected >0.5s of 24kHz speech, got {} samples",
        pcm.len()
    );
    let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(peak > 0.05, "Expected audible speech waveform, peak={peak}");

    let out_dir = std::env::temp_dir().join("flm_pocket_tts_test");
    std::fs::create_dir_all(&out_dir)?;
    let wav = encode_wav_pcm16_mono(&pcm, model.sample_rate_hz())?;
    let wav_path = out_dir.join("pocket_tts_test.wav");
    std::fs::write(&wav_path, &wav)?;
    Ok(())
}
