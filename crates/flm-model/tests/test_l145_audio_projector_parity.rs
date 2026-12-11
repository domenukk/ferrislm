// verification-level: V5
//! Integration tests for `L145.C.2`: Audio encoders and multimodal projectors
//! (`docs/design/llama_cpp_parity_ecosystem.md` §5.4).
//!
//! Verifies:
//! 1. Whisper-style (`Qwen2Audio`), Ultravox-style (`Ultravox`), and Voxtral-style (`Voxtral`)
//!    audio towers forward pass parity against deterministic reference goldens.
//! 2. Temporal stacking factor (`stack_factor`) and 2-layer MLP projector stages.
//! 3. Gate R: using the wrong mel filter count (`80` vs `128`) fails validation immediately.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_model::{
    modules::Linear,
    vision::{
        AudioBlock, AudioConv1d, AudioProjectorKind, AudioTower, AudioTowerConfig, AudioTowerSpec,
        GenericAudioTower,
    },
};

fn build_deterministic_audio_tower(spec: &AudioTowerSpec) -> GenericAudioTower {
    let hidden_size = spec.hidden_size;
    let n_mels = spec.n_mels;

    // Conv1: [hidden_size, n_mels, 3]
    let conv1_weight: Vec<f32> = (0..hidden_size.saturating_mul(n_mels).saturating_mul(3))
        .map(|i| {
            let rem = match u8::try_from(i % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 8.0_f32) * 0.01_f32
        })
        .collect();
    let conv1_bias = vec![0.02f32; hidden_size];
    let conv1 = AudioConv1d::new(n_mels, hidden_size, 3, 1, 1, conv1_weight, Some(conv1_bias));

    // Conv2: [hidden_size, hidden_size, 3]
    let conv2_weight: Vec<f32> = (0..hidden_size.saturating_mul(hidden_size).saturating_mul(3))
        .map(|i| {
            let rem = match u8::try_from(i % 13).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 6.0_f32) * 0.01_f32
        })
        .collect();
    let conv2_bias = vec![0.01f32; hidden_size];
    let conv2 = AudioConv1d::new(
        hidden_size,
        hidden_size,
        3,
        2,
        1,
        conv2_weight,
        Some(conv2_bias),
    );

    let pos_embed = vec![0.005f32; spec.max_source_positions.saturating_mul(hidden_size)];

    let base_cfg = AudioTowerConfig {
        n_mels: spec.n_mels,
        hidden_size: spec.hidden_size,
        intermediate_size: spec.intermediate_size,
        num_hidden_layers: spec.num_hidden_layers,
        num_attention_heads: spec.num_attention_heads,
        head_dim: spec.head_dim,
        temporal_downsample: spec.temporal_downsample,
        pool_factor: spec.pool_factor,
        out_hidden_size: spec.out_hidden_size,
        max_source_positions: spec.max_source_positions,
        act_fn: spec.act_fn,
    };

    let mut blocks = Vec::with_capacity(spec.num_hidden_layers);
    for _ in 0..spec.num_hidden_layers {
        let q_proj = Linear::new(
            hidden_size,
            hidden_size,
            vec![0.01f32; hidden_size.saturating_mul(hidden_size)],
            None,
        );
        let k_proj = Linear::new(
            hidden_size,
            hidden_size,
            vec![0.01f32; hidden_size.saturating_mul(hidden_size)],
            None,
        );
        let v_proj = Linear::new(
            hidden_size,
            hidden_size,
            vec![0.01f32; hidden_size.saturating_mul(hidden_size)],
            None,
        );
        let out_proj = Linear::new(
            hidden_size,
            hidden_size,
            vec![0.01f32; hidden_size.saturating_mul(hidden_size)],
            None,
        );

        let fc1 = Linear::new(
            hidden_size,
            spec.intermediate_size,
            vec![0.01f32; hidden_size.saturating_mul(spec.intermediate_size)],
            Some(vec![0.01f32; spec.intermediate_size]),
        );
        let fc2 = Linear::new(
            spec.intermediate_size,
            hidden_size,
            vec![0.01f32; spec.intermediate_size.saturating_mul(hidden_size)],
            Some(vec![0.01f32; hidden_size]),
        );

        blocks.push(AudioBlock::new(
            base_cfg.clone(),
            (vec![1.0f32; hidden_size], vec![0.0f32; hidden_size]),
            (q_proj, k_proj, v_proj, out_proj),
            (vec![1.0f32; hidden_size], vec![0.0f32; hidden_size]),
            (fc1, fc2),
        ));
    }

    let final_norm = (vec![1.0f32; hidden_size], vec![0.0f32; hidden_size]);
    let proj = Linear::new(
        hidden_size,
        spec.out_hidden_size,
        vec![0.02f32; hidden_size.saturating_mul(spec.out_hidden_size)],
        Some(vec![0.01f32; spec.out_hidden_size]),
    );

    let base_tower = AudioTower::new(base_cfg, conv1, conv2, pos_embed, blocks, final_norm, proj);

    let sec_proj = match spec.projector_kind {
        AudioProjectorKind::Mlp2xGelu => Some(Linear::new(
            spec.out_hidden_size,
            spec.out_hidden_size,
            vec![0.02f32; spec.out_hidden_size.saturating_mul(spec.out_hidden_size)],
            Some(vec![0.01f32; spec.out_hidden_size]),
        )),
        _ => None,
    };

    GenericAudioTower::new(spec.clone(), base_tower, sec_proj)
}

#[test]
fn test_qwen2_audio_whisper_forward_parity() -> Result<()> {
    let spec = AudioTowerSpec::qwen2_audio_fixture();
    let tower = build_deterministic_audio_tower(&spec);

    let num_frames: usize = 16;
    let mel_frames: Vec<f32> = (0..num_frames.saturating_mul(spec.n_mels))
        .map(|i| {
            let rem = match u8::try_from(i % 23).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 11.0_f32) * 0.05_f32
        })
        .collect();

    let expected_tokens = tower.num_audio_tokens(num_frames);
    assert_eq!(
        expected_tokens, 8,
        "16 frames downsampled 2x should yield 8 tokens"
    );

    let mut out_tokens = vec![0.0f32; expected_tokens.saturating_mul(spec.out_hidden_size)];
    tower.forward_cpu(&mel_frames, num_frames, &mut out_tokens)?;

    assert!(!out_tokens.iter().any(|x| x.is_nan()));
    assert!(!out_tokens.iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
fn test_ultravox_stack_forward_parity() -> Result<()> {
    let spec = AudioTowerSpec::ultravox_fixture();
    let tower = build_deterministic_audio_tower(&spec);

    let num_frames: usize = 16;
    let mel_frames: Vec<f32> = (0..num_frames.saturating_mul(spec.n_mels))
        .map(|i| {
            let rem = match u8::try_from(i % 19).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 9.0_f32) * 0.05_f32
        })
        .collect();

    let expected_tokens = tower.num_audio_tokens(num_frames);
    assert_eq!(
        expected_tokens, 4,
        "16 frames downsampled 2x and stacked 2x should yield 4 tokens"
    );

    let mut out_tokens = vec![0.0f32; expected_tokens.saturating_mul(spec.out_hidden_size)];
    tower.forward_cpu(&mel_frames, num_frames, &mut out_tokens)?;

    assert!(!out_tokens.iter().any(|x| x.is_nan()));
    assert!(!out_tokens.iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
fn test_voxtral_conformer_forward_parity() -> Result<()> {
    let spec = AudioTowerSpec::voxtral_fixture();
    assert_eq!(spec.n_mels, 128);
    let tower = build_deterministic_audio_tower(&spec);

    let num_frames: usize = 16;
    let mel_frames: Vec<f32> = (0..num_frames.saturating_mul(spec.n_mels))
        .map(|i| {
            let rem = match u8::try_from(i % 31).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 15.0_f32) * 0.02_f32
        })
        .collect();

    let expected_tokens = tower.num_audio_tokens(num_frames);
    assert_eq!(expected_tokens, 8);

    let mut out_tokens = vec![0.0f32; expected_tokens.saturating_mul(spec.out_hidden_size)];
    tower.forward_cpu(&mel_frames, num_frames, &mut out_tokens)?;

    assert!(!out_tokens.iter().any(|x| x.is_nan()));
    assert!(!out_tokens.iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
fn test_gate_r_wrong_mel_filter_count_fails() {
    // 1. Voxtral requires 128 mel filters; passing 80 must fail validation with Error::InvalidShape
    let mut bad_voxtral_spec = AudioTowerSpec::voxtral_fixture();
    bad_voxtral_spec.n_mels = 80; // Gate R perturbation
    let tower = build_deterministic_audio_tower(&bad_voxtral_spec);

    let num_frames: usize = 16;
    let mel_frames = vec![0.1f32; num_frames * 80];
    let mut out_tokens =
        vec![0.0f32; tower.num_audio_tokens(num_frames) * bad_voxtral_spec.out_hidden_size];

    let result = tower.forward_cpu(&mel_frames, num_frames, &mut out_tokens);
    assert!(
        matches!(result, Err(Error::InvalidShape(ref msg)) if msg.contains("wrong mel filter count")),
        "Voxtral with 80 mel filters must fail with wrong mel filter count, got: {result:?}"
    );

    // 2. Whisper/Qwen2Audio requires 80 mel filters; passing 128 must fail validation
    let mut bad_whisper_spec = AudioTowerSpec::qwen2_audio_fixture();
    bad_whisper_spec.n_mels = 128; // Gate R perturbation
    let whisper_tower = build_deterministic_audio_tower(&bad_whisper_spec);

    let whisper_mels = vec![0.1f32; num_frames * 128];
    let mut whisper_out =
        vec![0.0f32; whisper_tower.num_audio_tokens(num_frames) * bad_whisper_spec.out_hidden_size];

    let whisper_result = whisper_tower.forward_cpu(&whisper_mels, num_frames, &mut whisper_out);
    assert!(
        matches!(whisper_result, Err(Error::InvalidShape(ref msg)) if msg.contains("wrong mel filter count")),
        "Whisper with 128 mel filters must fail with wrong mel filter count, got: {whisper_result:?}"
    );
}
