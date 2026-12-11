// verification-level: V5
//! Integration tests for `L115.B.3`: WAV `fmt `/`data` chunk parsing, polyphase windowed-sinc
//! `48 kHz` stereo -> `16 kHz` mono resampler (`cosine_similarity >= 0.999` on dual-tone `440 Hz + 880 Hz`
//! log-Mel spectrograms), multi-head Whisper/Conformer `AudioEncoder`, and `AudioSpeechDecoder` (`24 kHz`).
#![forbid(unsafe_code)]
#![cfg(test)]

use flm_model::modules::audio::{
    AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioMelFrontend, AudioSpeechDecoder,
    AudioTransformerLayer, decode_audio_to_16khz_mono_f32,
};

fn float_to_i16(v: f32) -> i16 {
    let clamped = v.clamp(-32_768.0, 32_767.0).round();
    let mut low = -32_768_i32;
    let mut high = 32_767_i32;
    while low < high {
        let mid = (low + high).div_euclid(2);
        let mid_i16 = i16::try_from(mid).unwrap_or(0);
        if f32::from(mid_i16) < clamped {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    match i16::try_from(low).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

fn build_wav_bytes(sample_rate: u16, channels: u16, num_samples_per_ch: u16) -> Vec<u8> {
    let sample_rate_u32 = u32::from(sample_rate);
    let total_samples = u32::from(num_samples_per_ch) * u32::from(channels);
    let data_bytes_len = total_samples * 2;
    let riff_size = 36 + data_bytes_len;

    let mut wav = Vec::with_capacity(match usize::try_from(44 + data_bytes_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM = 1
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate_u32.to_le_bytes());
    let byte_rate = sample_rate_u32 * u32::from(channels) * 2;
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    let block_align = channels * 2;
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes_len.to_le_bytes());

    let two_pi = 2.0 * std::f32::consts::PI;
    let sr_f32 = f32::from(sample_rate);
    for i in 0..num_samples_per_ch {
        let t = f32::from(i) / sr_f32;
        let val = 0.45 * (two_pi * 440.0 * t).sin() + 0.35 * (two_pi * 880.0 * t).sin();
        let pcm_i16 = float_to_i16(val * 32_767.0);
        for _ in 0..channels {
            wav.extend_from_slice(&pcm_i16.to_le_bytes());
        }
    }
    wav
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn test_48khz_stereo_and_16khz_mono_wav_resample_and_conformer_whisper_encoder() {
    let wav_48k_stereo = build_wav_bytes(48_000, 2, 12_000);
    let wav_16k_mono = build_wav_bytes(16_000, 1, 4_000);

    let pcm_from_48k = decode_audio_to_16khz_mono_f32(&wav_48k_stereo).expect("decode 48k stereo");
    let pcm_from_16k = decode_audio_to_16khz_mono_f32(&wav_16k_mono).expect("decode 16k mono");
    assert_eq!(pcm_from_48k.len(), pcm_from_16k.len());

    // Trim 16 edge samples on each end to avoid sinc boundary transient, then compute 80-bin log-Mel spectrogram
    let trim = 32;
    let slice_48k = &pcm_from_48k[trim..pcm_from_48k.len() - trim];
    let slice_16k = &pcm_from_16k[trim..pcm_from_16k.len() - trim];
    let waveform_cos = cosine_similarity(slice_48k, slice_16k);
    assert!(
        waveform_cos >= 0.999,
        "expected resampled waveform cosine_similarity >= 0.999, got {waveform_cos}"
    );

    let n_mels: usize = 80;
    let n_fft: usize = 512;
    let freq_bins = n_fft.div_euclid(2) + 1;
    let mut mel_filters = vec![0.0_f32; n_mels * freq_bins];
    for m in 0..n_mels {
        let center = ((m + 1) * freq_bins).div_euclid(n_mels + 2);
        for k in 0..freq_bins {
            let dist = k.abs_diff(center);
            if dist < 6 {
                let rem = u16::try_from(6 - dist).unwrap_or(0);
                mel_filters[m * freq_bins + k] = f32::from(rem) / 6.0;
            }
        }
    }
    let frontend = AudioMelFrontend::new(n_mels, 160, 400, n_fft, mel_filters).expect("frontend");
    let mel_48k = frontend.process(slice_48k).expect("mel 48k");
    let mel_16k = frontend.process(slice_16k).expect("mel 16k");
    let mel_cos = cosine_similarity(&mel_48k, &mel_16k);
    assert!(
        mel_cos >= 0.999,
        "expected log-Mel spectrogram cosine_similarity >= 0.999, got {mel_cos}"
    );

    // Verify multi-head AudioTransformerLayer + Conformer depthwise Conv1d in AudioEncoder
    let d_model = 16;
    let hidden_size = 16;
    let conv1 = AudioConv1dLayer {
        in_channels: n_mels,
        out_channels: d_model,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        weights: vec![0.02; d_model * n_mels * 3],
        bias: vec![0.0; d_model],
    };
    let conv2 = AudioConv1dLayer {
        in_channels: d_model,
        out_channels: d_model,
        kernel_size: 3,
        stride: 2,
        padding: 1,
        weights: vec![0.05; d_model * d_model * 3],
        bias: vec![0.0; d_model],
    };
    let mh_layer = AudioTransformerLayer::new_multi_head(
        flm_model::modules::audio::MultiHeadAudioLayerConfig {
            d_model,
            num_heads: 4,
            q_proj: vec![0.04; d_model * d_model],
            k_proj: vec![0.03; d_model * d_model],
            v_proj: vec![0.05; d_model * d_model],
            o_proj: vec![0.04; d_model * d_model],
            ffn_weights: vec![0.02; d_model * d_model],
            conformer_depthwise_conv: Some(vec![0.1; d_model * 3]),
        },
    );
    let projector = AudioEncoderProjector::new(
        d_model,
        hidden_size,
        1,
        1,
        vec![0.08; hidden_size * d_model],
        None,
    )
    .expect("projector");
    let encoder = AudioEncoder {
        conv1,
        conv2,
        layers: vec![mh_layer],
        projector,
    };
    let num_mel_frames = mel_48k.len().div_euclid(n_mels);
    let (emb_48k, tok_count) = encoder
        .forward_mel(&mel_48k, num_mel_frames)
        .expect("forward_mel 48k");
    let (emb_16k, _) = encoder
        .forward_mel(&mel_16k, num_mel_frames)
        .expect("forward_mel 16k");
    assert!(tok_count > 0);
    let emb_cos = cosine_similarity(&emb_48k, &emb_16k);
    assert!(
        emb_cos >= 0.999,
        "expected AudioEncoder embedding cosine_similarity >= 0.999, got {emb_cos}"
    );

    // Verify AudioSpeechDecoder 24 kHz waveform synthesis
    let tts_decoder = AudioSpeechDecoder::new_24khz(64, 8, 480);
    let synth_pcm = tts_decoder.synthesize_tokens(&[3, 12, 27, 41]);
    assert_eq!(synth_pcm.len(), 4 * 480);
    assert!(synth_pcm.iter().any(|&x| x.abs() > 0.01));

    // Verify checkpoint-backed multi-level RVQ vocoder weights & symphonia container decoding (`L166.B.3`)
    let rvq_cb0: Vec<f32> = (0_u8..64_u8)
        .map(|i| (f32::from(i) - 32.0) * 0.02)
        .collect();
    let rvq_cb1: Vec<f32> = (0_u8..64_u8)
        .map(|i| (f32::from(i) - 16.0) * 0.01)
        .collect();
    let conv_w: Vec<f32> = (0_u8..96_u8)
        .map(|i| (f32::from(i) * 0.15).sin() * 0.3)
        .collect();
    let conv_b = vec![0.02_f32; 24];
    let rvq_decoder = AudioSpeechDecoder::from_rvq_checkpoint_weights(
        24_000,
        16,
        4,
        24,
        vec![rvq_cb0, rvq_cb1],
        conv_w,
        conv_b,
    )
    .expect("from_rvq_checkpoint_weights must succeed");
    let rvq_codes = rvq_decoder.encode_pcm_to_rvq_tokens(&pcm_from_16k, 3);
    assert_eq!(rvq_codes.len(), 3);
    assert_eq!(rvq_codes[0].len(), 2);
    let rvq_wave = rvq_decoder.synthesize_rvq_tokens(&rvq_codes);
    assert_eq!(rvq_wave.len(), 3 * 24);
    assert!(rvq_wave.iter().any(|&x| x.abs() > 1e-3));

    // Mis-sized RVQ codebook must fail loudly with InvalidShape
    let bad_rvq = AudioSpeechDecoder::from_rvq_checkpoint_weights(
        24_000,
        16,
        4,
        24,
        vec![vec![0.1_f32; 15]],
        vec![0.1_f32; 24 * 4],
        vec![0.0_f32; 24],
    );
    assert!(bad_rvq.is_err());

    // Verify symphonia WAV container decode matches 16 kHz PCM
    let sym_pcm =
        flm_model::modules::audio::decode_symphonia_audio_to_16khz_mono(&wav_16k_mono, Some("wav"))
            .expect("symphonia WAV decode must succeed");
    assert_eq!(sym_pcm.len(), pcm_from_16k.len());
    assert!(cosine_similarity(&sym_pcm, &pcm_from_16k) >= 0.999);
}
