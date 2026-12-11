// verification-level: V5
//!
//! Audio module tests
#![cfg(test)]

use flm_model::modules::audio::{AudioEncoderProjector, AudioMelFrontend};

#[test]
fn test_audio_mel_frontend_frames() {
    let n_mels = 80;
    let hop_length = 160;
    let window_size = 400;
    let n_fft = 512;

    let mel_filters = vec![0.1f32; n_mels * ((n_fft >> 1) + 1)];
    let frontend =
        AudioMelFrontend::new(n_mels, hop_length, window_size, n_fft, mel_filters).unwrap();

    // Test PCM length
    let pcm = vec![0.0f32; 16000]; // 1 second
    let mel_frames = frontend.process(&pcm).unwrap();

    // Number of frames: (16000 - 400) / 160 + 1 = 98 frames
    let expected_frames = 98;
    assert_eq!(mel_frames.len(), expected_frames * n_mels);
}

#[test]
fn test_audio_mel_frontend_energy() {
    let n_mels = 80;
    let hop_length = 160;
    let window_size = 400;
    let n_fft = 512;

    let filter_len = (n_fft >> 1) + 1;
    let mut mel_filters = vec![0.0f32; n_mels * filter_len];

    // Make the first mel bin react to the 10th FFT bin
    mel_filters[10] = 1.0;

    let frontend =
        AudioMelFrontend::new(n_mels, hop_length, window_size, n_fft, mel_filters).unwrap();

    // Create a pure sine wave at a frequency that falls into bin 10
    // bin 10 frequency is 10 * sr / n_fft = 10 * 16000 / 512 = 312.5 Hz
    let sr_samples: usize = 16000;
    let sr = 16000.0f32;
    let freq = 312.5f32;
    let mut pcm = vec![0.0f32; sr_samples];
    for (i, sample) in pcm.iter_mut().enumerate() {
        let i_f = f32::from(u16::try_from(i).unwrap());
        *sample = (2.0 * std::f32::consts::PI * freq * i_f / sr).sin();
    }

    let mel_frames = frontend.process(&pcm).unwrap();
    assert_ne!(mel_frames.len(), 0);

    // Check first mel bin for first frame. It should have high energy (log10 > 0)
    let first_bin_val = mel_frames[0];
    let second_bin_val = mel_frames[1];

    assert!(first_bin_val > second_bin_val); // First bin has signal, second is near -10 (log10(1e-10))
}

#[test]
fn test_audio_encoder_projector() {
    let n_mels = 80;
    let hidden_size = 32;
    let kernel_size = 2; // Pair 2 frames together
    let stride = 2; // non-overlapping

    let weights = vec![0.5f32; hidden_size * n_mels * kernel_size];
    let bias = vec![0.1f32; hidden_size];

    let projector = AudioEncoderProjector::new(
        n_mels,
        hidden_size,
        kernel_size,
        stride,
        weights,
        Some(bias),
    )
    .unwrap();

    let num_mel_frames = 10;
    let mel_frames = vec![1.0f32; num_mel_frames * n_mels];

    let output = projector.project(&mel_frames).unwrap();

    // 10 frames, kernel 2, stride 2 -> (10 - 2)/2 + 1 = 5 tokens
    assert_eq!(output.len(), 5 * hidden_size);

    // each output is sum(1.0 * 0.5) over 160 elements + 0.1 = 160 * 0.5 + 0.1 = 80.1
    for &val in &output {
        assert!((val - 80.1).abs() < 1e-4);
    }
}
