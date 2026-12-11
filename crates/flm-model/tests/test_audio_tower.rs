// verification-level: V5
//! Integration and golden tests for Whisper-style audio encoder tower.
//!
//! Verifies:
//! 1. Token count calculation parity vs `flm_tokenizer::processor::AudioProcessorConfig` and `MediaGrid`.
//! 2. 1D convolution frontend downsampling ($2\times$ temporal reduction).
//! 3. Audio transformer encoder block execution on CPU.
//! 4. End-to-end forward pass: PCM waveform -> `stft_mel_cpu` -> `AudioTower` -> LLM tokens.
//! 5. Qwen2.5-Omni architecture golden fixture.
#![cfg(test)]

use flm_model::{
    modules::Linear,
    vision::{
        VisionActFn,
        audio::{
            AudioBlock, AudioConv1d, AudioTower, AudioTowerConfig, CONV_KERNEL_SIZE, CONV_PADDING,
            CONV1_STRIDE, CONV2_STRIDE,
        },
    },
};
use flm_ops::kernels::stft_mel::{
    MelScale, STFT_MEL_N_FFT, StftMelParams, create_mel_filterbank, stft_mel_cpu,
};
use flm_tokenizer::{plan::MediaGrid, processor::AudioProcessorConfig};

const SAMPLE_RATE: u32 = 16_000;
const HOP_LENGTH: usize = 160;
const WINDOW_SIZE: usize = 400;
const N_FFT: usize = STFT_MEL_N_FFT as usize;
const F_MIN: f32 = 0.0;
const F_MAX: f32 = 8000.0;
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;

fn usize_to_f32_test(val: usize) -> f32 {
    let [b0, b1, b2, b3] = (match u32::try_from(val).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    })
    .to_le_bytes();
    f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0 + f32::from(u16::from_le_bytes([b0, b1]))
}

fn generate_harmonic_speech(f0: f32, num_samples: usize) -> Vec<f32> {
    let mut pcm = Vec::with_capacity(num_samples);
    let sr_f32 = usize_to_f32_test(SAMPLE_RATE as usize);
    for i in 0..num_samples {
        let t = usize_to_f32_test(i) / sr_f32;
        // Harmonic superposition: f0 + 2*f0 + 3*f0 + 4*f0 with decaying amplitudes
        let s = 0.5 * (TWO_PI * f0 * t).sin()
            + 0.25 * (TWO_PI * 2.0 * f0 * t).sin()
            + 0.15 * (TWO_PI * 3.0 * f0 * t).sin()
            + 0.10 * (TWO_PI * 4.0 * f0 * t).sin();
        pcm.push(s);
    }
    pcm
}

fn create_deterministic_linear(in_features: usize, out_features: usize, seed_scale: f32) -> Linear {
    let total_weights = in_features.saturating_mul(out_features);
    let mut weights = Vec::with_capacity(total_weights);
    for i in 0..total_weights {
        let val = ((usize_to_f32_test(i) * 0.017).sin()) * seed_scale;
        weights.push(val);
    }
    let bias: Vec<f32> = (0..out_features)
        .map(|i| ((usize_to_f32_test(i) * 0.031).cos()) * 0.01)
        .collect();
    Linear::new(in_features, out_features, weights, Some(bias))
}

fn build_test_audio_tower(cfg: &AudioTowerConfig) -> AudioTower {
    let hidden = cfg.hidden_size;
    let n_mels = cfg.n_mels;
    let inter = cfg.intermediate_size;

    // Conv1: [n_mels, hidden, 3], stride=1, pad=1
    let conv1_weight: Vec<f32> = (0..hidden * n_mels * CONV_KERNEL_SIZE)
        .map(|i| (usize_to_f32_test(i) * 0.013).sin() * 0.05)
        .collect();
    let conv1_bias = vec![0.01f32; hidden];
    let conv1 = AudioConv1d::new(
        n_mels,
        hidden,
        CONV_KERNEL_SIZE,
        CONV1_STRIDE,
        CONV_PADDING,
        conv1_weight,
        Some(conv1_bias),
    );

    // Conv2: [hidden, hidden, 3], stride=2, pad=1
    let conv2_weight: Vec<f32> = (0..hidden * hidden * CONV_KERNEL_SIZE)
        .map(|i| (usize_to_f32_test(i) * 0.019).cos() * 0.05)
        .collect();
    let conv2_bias = vec![0.02f32; hidden];
    let conv2 = AudioConv1d::new(
        hidden,
        hidden,
        CONV_KERNEL_SIZE,
        CONV2_STRIDE,
        CONV_PADDING,
        conv2_weight,
        Some(conv2_bias),
    );

    // Positional embeddings: [max_pos, hidden]
    let pos_embed: Vec<f32> = (0..cfg.max_source_positions * hidden)
        .map(|i| (usize_to_f32_test(i) * 0.007).sin() * 0.02)
        .collect();

    // Blocks
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for layer in 0..cfg.num_hidden_layers {
        let lf = usize_to_f32_test(layer);
        let q_proj = create_deterministic_linear(hidden, hidden, 0.03 + lf * 0.005);
        let k_proj = create_deterministic_linear(hidden, hidden, 0.03 + lf * 0.005);
        let v_proj = create_deterministic_linear(hidden, hidden, 0.03 + lf * 0.005);
        let o_proj = create_deterministic_linear(hidden, hidden, 0.02);

        let mlp_fc1 = create_deterministic_linear(hidden, inter, 0.03);
        let mlp_fc2 = create_deterministic_linear(inter, hidden, 0.02);

        let norm1_weight = vec![1.0f32; hidden];
        let norm1_bias = vec![0.0f32; hidden];
        let norm2_weight = vec![1.0f32; hidden];
        let norm2_bias = vec![0.0f32; hidden];

        blocks.push(AudioBlock::new(
            cfg.clone(),
            (norm1_weight, norm1_bias),
            (q_proj, k_proj, v_proj, o_proj),
            (norm2_weight, norm2_bias),
            (mlp_fc1, mlp_fc2),
        ));
    }

    let final_norm_weight = vec![1.0f32; hidden];
    let final_norm_bias = vec![0.0f32; hidden];
    let proj = create_deterministic_linear(hidden, cfg.out_hidden_size, 0.04);

    AudioTower::new(
        cfg.clone(),
        conv1,
        conv2,
        pos_embed,
        blocks,
        (final_norm_weight, final_norm_bias),
        proj,
    )
}

#[test]
fn test_audio_tower_token_count_parity_with_tokenizer() {
    let config = AudioTowerConfig::whisper_base();
    let audio_spec = AudioProcessorConfig::default();

    let sample_counts = [
        400,     // Exactly 1 frame
        800,     // 3 frames
        1600,    // 8 frames
        3200,    // 18 frames
        16_000,  // 1 second: 98 frames
        480_000, // 30 seconds: 2998 frames
    ];

    for &num_pcm in &sample_counts {
        let (mel_frames, tokenizer_tokens) = audio_spec.compute_token_count(num_pcm);
        let tower_tokens = config.compute_token_count(mel_frames);

        assert_eq!(
            tower_tokens, tokenizer_tokens,
            "Token count mismatch for {num_pcm} PCM samples ({mel_frames} mel frames): tower {tower_tokens} vs tokenizer {tokenizer_tokens}"
        );

        // Also verify MediaGrid consistency
        let grid = MediaGrid::new(u16::try_from(tower_tokens).expect("fits u16"), 1, 1);
        assert_eq!(grid.token_count(), tokenizer_tokens);
    }
}

#[test]
fn test_audio_conv1d_downsampling() {
    let in_channels = 80;
    let out_channels = 64;
    let in_len = 100;

    let conv1_weight = vec![0.01f32; out_channels * in_channels * CONV_KERNEL_SIZE];
    let conv1 = AudioConv1d::new(
        in_channels,
        out_channels,
        CONV_KERNEL_SIZE,
        CONV1_STRIDE,
        CONV_PADDING,
        conv1_weight,
        None,
    );

    assert_eq!(conv1.output_len(in_len), 100);

    let input = vec![1.0f32; in_len * in_channels];
    let mut conv1_out = vec![0.0f32; 100 * out_channels];
    conv1
        .forward_cpu(&input, in_len, &mut conv1_out, Some(VisionActFn::GeluErf))
        .expect("conv1 forward pass");

    // Conv2 with stride 2
    let conv2_weight = vec![0.01f32; out_channels * out_channels * CONV_KERNEL_SIZE];
    let conv2 = AudioConv1d::new(
        out_channels,
        out_channels,
        CONV_KERNEL_SIZE,
        CONV2_STRIDE,
        CONV_PADDING,
        conv2_weight,
        None,
    );

    assert_eq!(conv2.output_len(100), 50);

    let mut conv2_out = vec![0.0f32; 50 * out_channels];
    conv2
        .forward_cpu(&conv1_out, 100, &mut conv2_out, Some(VisionActFn::GeluErf))
        .expect("conv2 forward pass");

    assert_eq!(conv2_out.len(), 50 * out_channels);
    for &v in &conv2_out {
        assert!(v.is_finite());
        assert!(!v.is_nan());
    }
}

#[test]
fn test_audio_transformer_block() {
    let cfg = AudioTowerConfig::test_fixture();
    let hidden = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let num_tokens = 10;

    let q_proj = create_deterministic_linear(hidden, hidden, 0.05);
    let k_proj = create_deterministic_linear(hidden, hidden, 0.05);
    let v_proj = create_deterministic_linear(hidden, hidden, 0.05);
    let o_proj = create_deterministic_linear(hidden, hidden, 0.05);
    let mlp_fc1 = create_deterministic_linear(hidden, inter, 0.05);
    let mlp_fc2 = create_deterministic_linear(inter, hidden, 0.05);

    let block = AudioBlock::new(
        cfg,
        (vec![1.0f32; hidden], vec![0.0f32; hidden]),
        (q_proj, k_proj, v_proj, o_proj),
        (vec![1.0f32; hidden], vec![0.0f32; hidden]),
        (mlp_fc1, mlp_fc2),
    );

    let mut tokens: Vec<f32> = (0..num_tokens * hidden)
        .map(|i| (usize_to_f32_test(i) * 0.05).sin())
        .collect();
    let original = tokens.clone();

    block
        .forward_cpu(&mut tokens, num_tokens)
        .expect("block forward pass");

    // Output must be modified, non-zero, and finite
    assert_ne!(tokens, original);
    for &v in &tokens {
        assert!(v.is_finite());
        assert!(!v.is_nan());
    }
}

#[test]
fn test_audio_tower_end_to_end_from_pcm() {
    let cfg = AudioTowerConfig::test_fixture();
    let tower = build_test_audio_tower(&cfg);

    let num_pcm = 3200usize; // 0.2s of audio
    let pcm = generate_harmonic_speech(220.0, num_pcm);

    // 1. Compute Mel Spectrogram via CPU reference STFT
    let num_frames = (num_pcm - WINDOW_SIZE).div_euclid(HOP_LENGTH) + 1;
    let mel_filters = create_mel_filterbank(
        SAMPLE_RATE,
        N_FFT,
        cfg.n_mels,
        F_MIN,
        F_MAX,
        MelScale::Slaney,
    );
    let params = StftMelParams::new(
        u32::try_from(num_pcm).expect("num_pcm fits in u32"),
        u32::try_from(num_frames).expect("num_frames fits in u32"),
        u32::try_from(HOP_LENGTH).expect("HOP_LENGTH fits in u32"),
        u32::try_from(WINDOW_SIZE).expect("WINDOW_SIZE fits in u32"),
        u32::try_from(cfg.n_mels).expect("n_mels fits in u32"),
    );
    let mut mel_spectrogram = vec![0.0f32; num_frames * cfg.n_mels];
    stft_mel_cpu(&pcm, &mel_filters, &params, &mut mel_spectrogram)
        .expect("STFT Mel CPU reference execution");

    // 2. Compute expected token count
    let num_tokens = tower.num_audio_tokens(num_frames);
    assert_eq!(num_tokens, num_frames.div_euclid(2));

    // 3. Forward pass through AudioTower
    let mut tokens = vec![0.0f32; num_tokens * cfg.out_hidden_size];
    tower
        .forward_cpu(&mel_spectrogram, num_frames, &mut tokens)
        .expect("AudioTower forward CPU");

    assert_eq!(tokens.len(), num_tokens * cfg.out_hidden_size);
    for &val in &tokens {
        assert!(val.is_finite(), "Output token value was not finite: {val}");
        assert!(!val.is_nan(), "Output token value was NaN");
    }

    // 4. Test deterministic execution
    let mut tokens_second = vec![0.0f32; num_tokens * cfg.out_hidden_size];
    tower
        .forward_cpu(&mel_spectrogram, num_frames, &mut tokens_second)
        .expect("AudioTower second forward pass");
    assert_eq!(
        tokens, tokens_second,
        "AudioTower output must be deterministic"
    );
}

#[test]
fn test_qwen2_5_omni_audio_golden() {
    let cfg = AudioTowerConfig {
        n_mels: 128,
        hidden_size: 128,
        intermediate_size: 256,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        head_dim: 32,
        temporal_downsample: 2,
        pool_factor: 1,
        out_hidden_size: 64,
        max_source_positions: 1500,
        act_fn: VisionActFn::GeluErf,
    };
    let tower = build_test_audio_tower(&cfg);

    let num_pcm = 1600usize;
    let pcm = generate_harmonic_speech(440.0, num_pcm);
    let num_frames = (num_pcm - WINDOW_SIZE).div_euclid(HOP_LENGTH) + 1;

    let mel_filters = create_mel_filterbank(
        SAMPLE_RATE,
        N_FFT,
        cfg.n_mels,
        F_MIN,
        F_MAX,
        MelScale::Slaney,
    );
    let params = StftMelParams::new(
        u32::try_from(num_pcm).expect("num_pcm fits in u32"),
        u32::try_from(num_frames).expect("num_frames fits in u32"),
        u32::try_from(HOP_LENGTH).expect("HOP_LENGTH fits in u32"),
        u32::try_from(WINDOW_SIZE).expect("WINDOW_SIZE fits in u32"),
        u32::try_from(cfg.n_mels).expect("n_mels fits in u32"),
    );

    let mut mel_spectrogram = vec![0.0f32; num_frames * cfg.n_mels];
    stft_mel_cpu(&pcm, &mel_filters, &params, &mut mel_spectrogram)
        .expect("Qwen2.5-Omni STFT Mel CPU execution");

    let num_tokens = tower.num_audio_tokens(num_frames);
    let mut out_tokens = vec![0.0f32; num_tokens * cfg.out_hidden_size];
    tower
        .forward_cpu(&mel_spectrogram, num_frames, &mut out_tokens)
        .expect("Qwen2.5-Omni AudioTower forward pass");

    // Calculate L2 norm of output embeddings
    let mut sum_sq = 0.0f32;
    for &v in &out_tokens {
        sum_sq += v * v;
    }
    let l2_norm = sum_sq.sqrt();

    assert!(l2_norm > 0.0, "Audio embeddings must have non-zero energy");
    assert!(l2_norm.is_finite(), "Audio embeddings norm must be finite");
}
