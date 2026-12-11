//! Unit tests verifying CPU vs. Vulkan/WGPU GPU numerical parity for [`AudioEncoder`],
//! [`AudioConv1dLayer`], [`AudioTransformerLayer`], and [`crate::loader::multimodal_loader::AudioTower`] (`L172.D.1`).

use fast_rands::RomuDuoJrRand;
use flm_common::Result;
use flm_testkit::{gpu::serial_guard, tolerance::max_abs_diff};

use super::{
    AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioError, AudioMelFrontend,
    AudioTransformerLayer, MultiHeadAudioLayerConfig,
};
use crate::modules::vision_transformer::tests::{for_each_test_registry, seeded_vec};

const AUDIO_PARITY_TOL: f32 = 1.0e-4;
const AUDIO_PCM_PARITY_TOL: f32 = 1.0e-3;
const SEED_AUDIO_ENC: u64 = 0xA0D1_0E4C_5501;
const SEED_AUDIO_TOWER: u64 = 0xA0D1_70E2_6602;
const TEST_WHISPER_HOP_LENGTH: usize = 160;
const TEST_WHISPER_WINDOW_SIZE: usize = 400;

fn build_test_whisper_frontend(rng: &mut RomuDuoJrRand, n_mels: usize) -> AudioMelFrontend {
    let n_fft = usize::try_from(flm_ops::kernels::stft_mel::STFT_MEL_N_FFT).expect("n_fft");
    let n_freqs = (n_fft >> 1) + 1;
    let mel_filters: Vec<f32> = seeded_vec(rng, n_mels * n_freqs, 0.1)
        .into_iter()
        .map(|v| v.abs() + 0.02_f32)
        .collect();
    AudioMelFrontend::new(
        n_mels,
        TEST_WHISPER_HOP_LENGTH,
        TEST_WHISPER_WINDOW_SIZE,
        n_fft,
        mel_filters,
    )
    .expect("valid test AudioMelFrontend")
}

fn build_seeded_audio_encoder(
    rng: &mut RomuDuoJrRand,
    n_mels: usize,
    d_model: usize,
    hidden_size: usize,
) -> AudioEncoder {
    let conv1 = AudioConv1dLayer {
        in_channels: n_mels,
        out_channels: d_model,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        weights: seeded_vec(rng, d_model * n_mels * 3, 0.15),
        bias: seeded_vec(rng, d_model, 0.05),
    };
    let conv2 = AudioConv1dLayer {
        in_channels: d_model,
        out_channels: d_model,
        kernel_size: 3,
        stride: 2,
        padding: 1,
        weights: seeded_vec(rng, d_model * d_model * 3, 0.15),
        bias: seeded_vec(rng, d_model, 0.05),
    };
    let layer_mh = AudioTransformerLayer::new_multi_head(MultiHeadAudioLayerConfig {
        d_model,
        num_heads: 2,
        q_proj: seeded_vec(rng, d_model * d_model, 0.2),
        k_proj: seeded_vec(rng, d_model * d_model, 0.2),
        v_proj: seeded_vec(rng, d_model * d_model, 0.2),
        o_proj: seeded_vec(rng, d_model * d_model, 0.2),
        ffn_weights: seeded_vec(rng, d_model * d_model, 0.2),
        conformer_depthwise_conv: Some(seeded_vec(rng, d_model * 3, 0.18)),
    });
    let layer_sp = AudioTransformerLayer {
        d_model,
        attn_weights: seeded_vec(rng, d_model * d_model, 0.2),
        ffn_weights: seeded_vec(rng, d_model * d_model, 0.2),
        num_heads: 1,
        k_proj: None,
        v_proj: None,
        o_proj: None,
        conformer_depthwise_conv: None,
    };
    let projector = AudioEncoderProjector::new(
        d_model,
        hidden_size,
        2,
        2,
        seeded_vec(rng, hidden_size * d_model * 2, 0.2),
        Some(seeded_vec(rng, hidden_size, 0.05)),
    )
    .expect("valid AudioEncoderProjector");

    AudioEncoder {
        conv1,
        conv2,
        layers: vec![layer_mh, layer_sp],
        projector,
    }
}

#[test]
fn test_audio_encoder_forward_mel_gpu_matches_cpu() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_AUDIO_ENC);
    let (n_mels, d_model, hidden_size, num_mel_frames) = (16, 12, 10, 12);
    let encoder = build_seeded_audio_encoder(&mut rng, n_mels, d_model, hidden_size);
    let mel = seeded_vec(&mut rng, num_mel_frames * n_mels, 0.7);

    let (cpu_out, cpu_toks) = encoder
        .forward_mel(&mel, num_mel_frames)
        .expect("CPU forward_mel");
    assert!(cpu_toks > 0);

    let mut short_o_layer = encoder.layers[0].clone();
    if let Some(ref mut o_w) = short_o_layer.o_proj {
        o_w.truncate(2);
    }
    let layer_in = seeded_vec(&mut rng, num_mel_frames * d_model, 0.4);

    for_each_test_registry(|dev_name, registry| {
        let (gpu_out, gpu_toks) = encoder
            .forward_mel_gpu(registry, &mel, num_mel_frames)
            .expect("GPU forward_mel_gpu");
        assert_eq!(cpu_toks, gpu_toks);
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < AUDIO_PARITY_TOL,
            "[{dev_name}] AudioEncoder forward_mel_gpu diff {diff} >= {AUDIO_PARITY_TOL}",
        );

        let err = short_o_layer
            .forward_gpu(registry, &layer_in, num_mel_frames)
            .expect_err("truncated o_proj must surface AudioError::Compute");
        assert!(
            matches!(err, AudioError::Compute(_)),
            "[{dev_name}] expected AudioError::Compute, got {err:?}",
        );
        Ok(())
    })
}

#[test]
fn test_audio_encoder_encode_pcm16_gpu_and_audio_tower_parity() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_AUDIO_TOWER);
    let (n_mels, d_model, hidden_size) = (80, 16, 12);
    let encoder = build_seeded_audio_encoder(&mut rng, n_mels, d_model, hidden_size);
    let frontend = build_test_whisper_frontend(&mut rng, n_mels);
    let pcm16: Vec<i16> = (0..1280)
        .map(|i| {
            let angle = f32::from(u16::try_from(i).expect("idx")) * 0.09_f32;
            let sample = (angle.sin() * 14_000.0_f32).round();
            let sample_i32 = format!("{sample:.0}").parse::<i32>().expect("i32");
            i16::try_from(sample_i32).expect("i16")
        })
        .collect();
    let pcm_f32: Vec<f32> = pcm16.iter().map(|&s| f32::from(s) / 32_768.0_f32).collect();
    let num_frames = (pcm_f32.len() - frontend.window_size).div_euclid(frontend.hop_length) + 1;
    let stft_params = flm_ops::kernels::stft_mel::StftMelParams::new(
        u32::try_from(pcm_f32.len()).expect("num_samples u32"),
        u32::try_from(num_frames).expect("num_frames u32"),
        u32::try_from(frontend.hop_length).expect("hop_length u32"),
        u32::try_from(frontend.window_size).expect("window_size u32"),
        u32::try_from(n_mels).expect("n_mels u32"),
    );
    let mut cpu_mel = vec![0.0_f32; num_frames * n_mels];
    flm_ops::kernels::stft_mel::stft_mel_cpu(
        &pcm_f32,
        &frontend.mel_filters,
        &stft_params,
        &mut cpu_mel,
    )?;
    let (cpu_pcm_enc, cpu_pcm_toks) = encoder
        .forward_mel(&cpu_mel, num_frames)
        .expect("CPU forward_mel");

    let tower = crate::loader::multimodal_loader::AudioTower {
        d_model,
        audio_proj_dim: 14,
        hidden_size,
        conv1: encoder.conv1.clone(),
        conv2: encoder.conv2.clone(),
        layers: encoder.layers.clone(),
        output_proj_weight: seeded_vec(&mut rng, 14 * d_model, 0.2),
        output_proj_bias: seeded_vec(&mut rng, 14, 0.04),
        embed_audio_weight: seeded_vec(&mut rng, hidden_size * 14, 0.2),
    };
    let (cpu_tower, cpu_tower_f) = tower.forward_cpu(&cpu_mel, num_frames)?;

    for_each_test_registry(|dev_name, registry| {
        let (gpu_pcm_enc, gpu_pcm_toks) = encoder
            .encode_pcm16_gpu(registry, &frontend, &pcm16)
            .expect("GPU encode_pcm16_gpu");
        assert_eq!(cpu_pcm_toks, gpu_pcm_toks);
        let pcm_diff = max_abs_diff(&cpu_pcm_enc, &gpu_pcm_enc);
        assert!(
            pcm_diff < AUDIO_PCM_PARITY_TOL,
            "[{dev_name}] encode_pcm16_gpu diff {pcm_diff} >= {AUDIO_PCM_PARITY_TOL}",
        );

        let (gpu_tower, gpu_tower_f) = tower.forward_gpu(registry, &cpu_mel, num_frames)?;
        assert_eq!(cpu_tower_f, gpu_tower_f);
        let tower_diff = max_abs_diff(&cpu_tower, &gpu_tower);
        assert!(
            tower_diff < AUDIO_PARITY_TOL,
            "[{dev_name}] AudioTower forward_gpu diff {tower_diff} >= {AUDIO_PARITY_TOL}",
        );
        Ok(())
    })
}
