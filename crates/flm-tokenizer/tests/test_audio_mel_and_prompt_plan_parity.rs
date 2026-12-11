// verification-level: V5
//! Parity tests for WAV/PCM decoding, 16 kHz resampling, 80-bin log-Mel spectrogram extraction,
//! and `<|audio_pad|>` `PromptPlan` injection (`L93.A.1`).
#![cfg(test)]

use flm_tokenizer::{
    audio::{
        AUDIO_DEFAULT_HOP_LENGTH, AUDIO_DEFAULT_MEL_BINS, AUDIO_DEFAULT_N_FFT,
        AUDIO_EXPECTED_FRAMES_2_SEC, AUDIO_TARGET_SAMPLE_RATE_HZ, MelSpectrogramConfig,
        decode_and_inject_audio_into_prompt_plan,
    },
    processor::PromptPlan,
};

const TEST_AUDIO_DURATION_SECS: usize = 2;
const TEST_SAMPLE_RATE_HZ: u32 = AUDIO_TARGET_SAMPLE_RATE_HZ;
const TEST_AUDIO_TOKEN_ID: u32 = 32002;
const TEST_PROMPT_TEXT_PREFIX: u32 = 101;
const TEST_PROMPT_TEXT_SUFFIX: u32 = 102;
const WAV_HEADER_BYTES: usize = 44;

/// Precomputed 40-sample sine cycle for a 400 Hz tone at 16 kHz sampling rate.
const SINE_TABLE_I16: [i16; 40] = [
    0, 2504, 4940, 7241, 9345, 11195, 12741, 13941, 14762, 15182, 15182, 14762, 13941, 12741,
    11195, 9345, 7241, 4940, 2504, 0, -2504, -4940, -7241, -9345, -11195, -12741, -13941, -14762,
    -15182, -15182, -14762, -13941, -12741, -11195, -9345, -7241, -4940, -2504, 0, 0,
];

fn build_synthetic_2sec_wav_16khz_mono() -> Result<Vec<u8>, flm_common::Error> {
    let total_samples = (TEST_SAMPLE_RATE_HZ as usize)
        .checked_mul(TEST_AUDIO_DURATION_SECS)
        .ok_or_else(|| flm_common::Error::Config("sample count calculation overflow".to_owned()))?;
    let data_bytes = total_samples.saturating_mul(2);
    let riff_chunk_size = u32::try_from(36usize.saturating_add(data_bytes))
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let byte_rate = TEST_SAMPLE_RATE_HZ.saturating_mul(2);
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut wav = Vec::with_capacity(WAV_HEADER_BYTES + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_chunk_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // 1 channel
    wav.extend_from_slice(&TEST_SAMPLE_RATE_HZ.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    let data_bytes_u32 =
        u32::try_from(data_bytes).map_err(|err| flm_common::Error::Config(err.to_string()))?;
    wav.extend_from_slice(&data_bytes_u32.to_le_bytes());

    for idx in 0..total_samples {
        let pcm = match SINE_TABLE_I16.get(idx % SINE_TABLE_I16.len()) {
            Some(&val) => val,
            None => 0,
        };
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    Ok(wav)
}

#[test]
fn test_audio_mel_and_prompt_plan_parity() {
    let Ok(wav_bytes) = build_synthetic_2sec_wav_16khz_mono() else {
        panic!("synthetic wav build failed");
    };
    let mut plan = PromptPlan::from_tokens(vec![TEST_PROMPT_TEXT_PREFIX, TEST_PROMPT_TEXT_SUFFIX]);

    let mel_result =
        decode_and_inject_audio_into_prompt_plan(&wav_bytes, &mut plan, TEST_AUDIO_TOKEN_ID);
    let (mel, num_frames, num_audio_tokens) = match mel_result {
        Ok(m) => m,
        Err(err) => panic!("unexpected mel error: {err}"),
    };

    assert_eq!(AUDIO_TARGET_SAMPLE_RATE_HZ, 16_000);
    assert_eq!(AUDIO_DEFAULT_N_FFT, 512);
    assert_eq!(AUDIO_DEFAULT_HOP_LENGTH, 160);
    assert_eq!(AUDIO_EXPECTED_FRAMES_2_SEC, 198);
    assert_eq!(AUDIO_DEFAULT_MEL_BINS, 80);
    let cfg = MelSpectrogramConfig::default();
    assert_eq!(cfg.n_mels, AUDIO_DEFAULT_MEL_BINS);
    assert!(
        (198..=200).contains(&num_frames),
        "Expected ~198-200 frames for 2s 16kHz WAV, got {num_frames}"
    );
    assert!(mel.iter().all(|v| v.is_finite()));
    assert!(plan.has_media());
    assert_eq!(plan.len(), 2 + num_audio_tokens);

    let flat = plan.flatten_tokens();
    assert_eq!(flat.len(), 2 + num_audio_tokens);
    assert_eq!(flat[0], TEST_PROMPT_TEXT_PREFIX);
    assert_eq!(flat[1], TEST_PROMPT_TEXT_SUFFIX);
    assert!(
        flat[2..].iter().all(|&tok| tok == TEST_AUDIO_TOKEN_ID),
        "Expected trailing flattened tokens to equal <|audio_pad|> token ID"
    );
}

fn build_synthetic_wav(
    sample_rate_hz: u32,
    channels: u16,
    duration_secs: usize,
    amplitude_scale: i16,
) -> Result<Vec<u8>, flm_common::Error> {
    let frames = (sample_rate_hz as usize)
        .checked_mul(duration_secs)
        .ok_or_else(|| flm_common::Error::Config("frame count overflow".to_owned()))?;
    let total_samples = frames
        .checked_mul(usize::from(channels))
        .ok_or_else(|| flm_common::Error::Config("sample count overflow".to_owned()))?;
    let data_bytes = total_samples.saturating_mul(2);
    let riff_chunk_size = u32::try_from(36usize.saturating_add(data_bytes))
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let block_align = channels.saturating_mul(2);
    let byte_rate = sample_rate_hz.saturating_mul(u32::from(block_align));
    let bits_per_sample: u16 = 16;

    let mut wav = Vec::with_capacity(WAV_HEADER_BYTES + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_chunk_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    let data_bytes_u32 =
        u32::try_from(data_bytes).map_err(|err| flm_common::Error::Config(err.to_string()))?;
    wav.extend_from_slice(&data_bytes_u32.to_le_bytes());

    for frame_idx in 0..frames {
        let base = match SINE_TABLE_I16.get(frame_idx % SINE_TABLE_I16.len()) {
            Some(&v) => v.saturating_mul(amplitude_scale),
            None => 0,
        };
        for _ch in 0..channels {
            wav.extend_from_slice(&base.to_le_bytes());
        }
    }
    Ok(wav)
}

#[test]
fn test_audio_multirate_stereo_resampling_and_mixed_multimodal_prompt_plan() {
    use flm_tokenizer::{
        audio::{decode_wav_or_pcm, resample_to_16khz},
        plan::{MediaGrid, MediaKind, MediaSlot, MediaSource, PositionPlan},
    };

    const IMAGE_PAD_TOKEN_ID: u32 = 32001;
    const TEXT_END_TOKEN_A: u32 = 201;
    const TEXT_END_TOKEN_B: u32 = 202;

    // 1. Decode 48 kHz stereo WAV and 8 kHz mono WAV (1 sec each) and verify resampling to 16 kHz mono.
    let wav_48k_stereo = match build_synthetic_wav(48_000, 2, 1, 1) {
        Ok(b) => b,
        Err(err) => panic!("failed building 48k stereo wav: {err}"),
    };
    let wav_8k_mono = match build_synthetic_wav(8_000, 1, 1, 1) {
        Ok(b) => b,
        Err(err) => panic!("failed building 8k mono wav: {err}"),
    };
    let wav_48k_alt = match build_synthetic_wav(48_000, 2, 1, 2) {
        Ok(b) => b,
        Err(err) => panic!("failed building alternate 48k stereo wav: {err}"),
    };

    let decoded_48k = match decode_wav_or_pcm(&wav_48k_stereo) {
        Ok(d) => d,
        Err(err) => panic!("decode_wav_or_pcm 48k failed: {err}"),
    };
    assert_eq!(decoded_48k.sample_rate, 48_000);
    assert_eq!(decoded_48k.samples.len(), 48_000);

    let resampled_from_48k = resample_to_16khz(&decoded_48k.samples, decoded_48k.sample_rate);
    assert_eq!(resampled_from_48k.len(), 16_000);

    let mono_8khz_decoded = match decode_wav_or_pcm(&wav_8k_mono) {
        Ok(d) => d,
        Err(err) => panic!("decode_wav_or_pcm 8k failed: {err}"),
    };
    let mono_8khz_upsampled =
        resample_to_16khz(&mono_8khz_decoded.samples, mono_8khz_decoded.sample_rate);
    assert_eq!(mono_8khz_upsampled.len(), 16_000);

    // 2. Construct a mixed multimodal PromptPlan: [Text(2), Image(16), Audio(num_audio_tokens), Text(2)].
    let mut plan = PromptPlan::new_empty(PositionPlan::MRope(Vec::new()));
    plan.push_tokens(&[TEST_PROMPT_TEXT_PREFIX, TEST_PROMPT_TEXT_SUFFIX]);

    let img_grid = MediaGrid::new(1, 4, 4);
    let img_slot = MediaSlot::new(
        [0xAA; 32],
        MediaKind::Image,
        img_grid,
        MediaSource::Bytes(vec![1, 2, 3, 4]),
    )
    .with_placeholder_id(IMAGE_PAD_TOKEN_ID);
    let img_slot_id = plan.add_media_slot(img_slot);
    plan.push_media_segment(img_slot_id, MediaKind::Image, img_grid);

    let (_mel, num_frames, num_audio_tokens) = match decode_and_inject_audio_into_prompt_plan(
        &wav_48k_stereo,
        &mut plan,
        TEST_AUDIO_TOKEN_ID,
    ) {
        Ok(res) => res,
        Err(err) => panic!("inject audio failed: {err}"),
    };
    plan.push_tokens(&[TEXT_END_TOKEN_A, TEXT_END_TOKEN_B]);
    plan.recompute_positions();

    assert!(
        (98..=100).contains(&num_frames),
        "Expected ~98-100 mel frames for 1s audio, got {num_frames}"
    );
    assert_eq!(num_audio_tokens, num_frames.div_ceil(2));
    assert_eq!(plan.media().len(), 2);
    assert_eq!(plan.media()[0].kind, MediaKind::Image);
    assert_eq!(plan.media()[1].kind, MediaKind::Audio);

    // Verify flattened tokens match exact layout: [101, 102, 32001*16, 32002*num_audio_tokens, 201, 202]
    let flat = plan.flatten_tokens();
    let expected_total_len = 2 + 16 + num_audio_tokens + 2;
    assert_eq!(flat.len(), expected_total_len);
    assert_eq!(
        &flat[0..2],
        &[TEST_PROMPT_TEXT_PREFIX, TEST_PROMPT_TEXT_SUFFIX]
    );
    assert!(flat[2..18].iter().all(|&id| id == IMAGE_PAD_TOKEN_ID));
    assert!(
        flat[18..18 + num_audio_tokens]
            .iter()
            .all(|&id| id == TEST_AUDIO_TOKEN_ID)
    );
    assert_eq!(
        &flat[18 + num_audio_tokens..],
        &[TEXT_END_TOKEN_A, TEXT_END_TOKEN_B]
    );

    // 3. Verify rolling prefix hashes preserve shared image prefix and diverge on different audio bytes.
    let hashes_a = plan.compute_rolling_prefix_hashes();
    assert_eq!(hashes_a.len(), expected_total_len);

    let mut plan_b = PromptPlan::new_empty(PositionPlan::MRope(Vec::new()));
    plan_b.push_tokens(&[TEST_PROMPT_TEXT_PREFIX, TEST_PROMPT_TEXT_SUFFIX]);
    let img_slot_b = MediaSlot::new(
        [0xAA; 32],
        MediaKind::Image,
        img_grid,
        MediaSource::Bytes(vec![1, 2, 3, 4]),
    )
    .with_placeholder_id(IMAGE_PAD_TOKEN_ID);
    let img_slot_id_b = plan_b.add_media_slot(img_slot_b);
    plan_b.push_media_segment(img_slot_id_b, MediaKind::Image, img_grid);
    let (mel_b, frames_b, tokens_b) = match decode_and_inject_audio_into_prompt_plan(
        &wav_48k_alt,
        &mut plan_b,
        TEST_AUDIO_TOKEN_ID,
    ) {
        Ok(res) => res,
        Err(err) => panic!("inject alt audio failed: {err}"),
    };
    assert_eq!(frames_b, num_frames);
    assert_eq!(tokens_b, num_audio_tokens);
    assert_eq!(mel_b.len(), AUDIO_DEFAULT_MEL_BINS * frames_b);
    plan_b.push_tokens(&[TEXT_END_TOKEN_A, TEXT_END_TOKEN_B]);
    let hashes_b = plan_b.compute_rolling_prefix_hashes();

    // Prefix hashes up through the 2 text + 16 image tokens must be identical (prefix cache hit).
    assert_eq!(&hashes_a[..18], &hashes_b[..18]);
    // Prefix hashes across the audio tokens and trailing text must diverge.
    assert_ne!(hashes_a[18], hashes_b[18]);
    assert_ne!(hashes_a.last(), hashes_b.last());

    // 4. Verify malformed/truncated RIFF header returns an explicit Err.
    let truncated_riff = b"RIFF\x10\x00\x00\x00WAVEfmt ";
    assert!(
        decode_wav_or_pcm(truncated_riff).is_err(),
        "Truncated RIFF WAV header must return Err"
    );
}
