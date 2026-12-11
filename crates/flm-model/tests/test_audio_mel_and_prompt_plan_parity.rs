// verification-level: V5
//! Parity tests for `flm-tokenizer` log-Mel extraction and `flm-model` `AudioEncoder` lowering (`L93.A.1`).
#![cfg(test)]

use flm_model::modules::audio::{
    AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioTransformerLayer,
};
use flm_tokenizer::{
    audio::{
        DEFAULT_AUDIO_PAD_TOKEN_ID, DEFAULT_N_MELS, TARGET_SAMPLE_RATE_HZ,
        decode_and_inject_audio_into_prompt_plan,
    },
    plan::PromptPlan,
};

const TEST_AUDIO_DURATION_SECS: usize = 2;
const TEST_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;
const TEST_SINE_FREQ_HZ: f32 = 440.0;
const TEST_SINE_AMPLITUDE: f32 = 16000.0;
const TEST_AUDIO_D_MODEL: usize = 32;
const TEST_AUDIO_HIDDEN_SIZE: usize = 64;
const TEST_PROMPT_TEXT_PREFIX: u32 = 101;
const TEST_PROMPT_TEXT_SUFFIX: u32 = 102;
const WAV_HEADER_BYTES: usize = 44;

fn build_synthetic_2sec_wav_16khz_mono() -> Vec<u8> {
    let total_samples = (TEST_SAMPLE_RATE_HZ as usize) * TEST_AUDIO_DURATION_SECS;
    let data_bytes = total_samples * 2;
    let riff_chunk_size = u32::try_from(36 + data_bytes).expect("riff_chunk_size fits in u32");
    let byte_rate = TEST_SAMPLE_RATE_HZ * 2;
    let block_align: u16 = 2;
    let bits_per_sample: u16 = 16;
    let sample_rate_f32 = f32::from(u16::try_from(TEST_SAMPLE_RATE_HZ).expect("16kHz fits in u16"));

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
    let data_bytes_u32 = u32::try_from(data_bytes).expect("data_bytes fits in u32");
    wav.extend_from_slice(&data_bytes_u32.to_le_bytes());

    for idx in 0..total_samples {
        let idx_u16 = u16::try_from(idx).expect("sample index fits in u16");
        let t = f32::from(idx_u16) / sample_rate_f32;
        let unit = (2.0 * std::f32::consts::PI * TEST_SINE_FREQ_HZ * t).sin()
            * (TEST_SINE_AMPLITUDE / 32_768.0);
        let pcm = flm_model::modules::pocket_tts::quantize_pcm16_sample(unit);
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

#[test]
fn test_audio_mel_and_prompt_plan_parity() {
    let wav_bytes = build_synthetic_2sec_wav_16khz_mono();
    let mut plan = PromptPlan::from_tokens(vec![TEST_PROMPT_TEXT_PREFIX, TEST_PROMPT_TEXT_SUFFIX]);

    let mel_result =
        decode_and_inject_audio_into_prompt_plan(&wav_bytes, &mut plan, DEFAULT_AUDIO_PAD_TOKEN_ID);
    let (mel, num_frames, num_audio_tokens) = match mel_result {
        Ok(res) => res,
        Err(err) => panic!("unexpected mel error: {err}"),
    };

    assert!(
        (198..=200).contains(&num_frames),
        "Expected ~198-200 frames for 2s 16kHz WAV, got {num_frames}"
    );
    assert_eq!(mel.len(), DEFAULT_N_MELS * num_frames);
    assert!(mel.iter().all(|v| v.is_finite()));
    assert!(plan.has_media());
    assert_eq!(plan.len(), 2 + num_audio_tokens);

    // Lower through AudioEncoder (Conv1d stem + transformer layers + projector)
    let conv1 = AudioConv1dLayer {
        in_channels: DEFAULT_N_MELS,
        out_channels: TEST_AUDIO_D_MODEL,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        weights: vec![0.01f32; TEST_AUDIO_D_MODEL * DEFAULT_N_MELS * 3],
        bias: vec![0.0f32; TEST_AUDIO_D_MODEL],
    };
    let conv2 = AudioConv1dLayer {
        in_channels: TEST_AUDIO_D_MODEL,
        out_channels: TEST_AUDIO_D_MODEL,
        kernel_size: 3,
        stride: 2,
        padding: 1,
        weights: vec![0.01f32; TEST_AUDIO_D_MODEL * TEST_AUDIO_D_MODEL * 3],
        bias: vec![0.0f32; TEST_AUDIO_D_MODEL],
    };
    let layer = AudioTransformerLayer {
        d_model: TEST_AUDIO_D_MODEL,
        attn_weights: vec![0.01f32; TEST_AUDIO_D_MODEL * TEST_AUDIO_D_MODEL],
        ffn_weights: vec![0.01f32; TEST_AUDIO_D_MODEL * TEST_AUDIO_D_MODEL],
        num_heads: 1,
        k_proj: None,
        v_proj: None,
        o_proj: None,
        conformer_depthwise_conv: None,
    };
    let projector_res = AudioEncoderProjector::new(
        TEST_AUDIO_D_MODEL,
        TEST_AUDIO_HIDDEN_SIZE,
        1,
        1,
        vec![0.02f32; TEST_AUDIO_HIDDEN_SIZE * TEST_AUDIO_D_MODEL],
        Some(vec![0.0f32; TEST_AUDIO_HIDDEN_SIZE]),
    );
    let projector = match projector_res {
        Ok(p) => p,
        Err(err) => panic!("unexpected projector init error: {err:?}"),
    };

    let encoder = AudioEncoder {
        conv1,
        conv2,
        layers: vec![layer],
        projector,
    };

    let encoded_res = encoder.forward_mel(&mel, num_frames);
    assert!(encoded_res.is_ok());
    let (embeddings, out_tokens) = match encoded_res {
        Ok(res) => res,
        Err(err) => panic!("unexpected AudioEncoder forward_mel error: {err:?}"),
    };

    assert_eq!(out_tokens, num_audio_tokens);
    assert_eq!(embeddings.len(), num_audio_tokens * TEST_AUDIO_HIDDEN_SIZE);
    assert!(embeddings.iter().all(|v| v.is_finite()));

    // Verify scattering AudioEncoder embeddings into the flattened PromptPlan `<|audio_pad|>` slots
    // replaces every `<|audio_pad|>` position and preserves surrounding text token embeddings.
    plan.push_token(TEST_PROMPT_TEXT_SUFFIX);
    let flat_tokens = plan.flatten_tokens();
    assert_eq!(flat_tokens.len(), 2 + num_audio_tokens + 1);

    let mut prompt_hidden = vec![-1.0_f32; flat_tokens.len() * TEST_AUDIO_HIDDEN_SIZE];
    let mut scattered_audio_frames = 0usize;
    for (pos, &tok) in flat_tokens.iter().enumerate() {
        if tok == DEFAULT_AUDIO_PAD_TOKEN_ID {
            let src_start = scattered_audio_frames * TEST_AUDIO_HIDDEN_SIZE;
            let dst_start = pos * TEST_AUDIO_HIDDEN_SIZE;
            prompt_hidden[dst_start..dst_start + TEST_AUDIO_HIDDEN_SIZE]
                .copy_from_slice(&embeddings[src_start..src_start + TEST_AUDIO_HIDDEN_SIZE]);
            scattered_audio_frames += 1;
        }
    }
    assert_eq!(scattered_audio_frames, num_audio_tokens);
    // Prefix text tokens (positions 0 and 1) and trailing text token must retain their original embedding (-1.0).
    assert!(
        prompt_hidden[0..2 * TEST_AUDIO_HIDDEN_SIZE]
            .iter()
            .all(|&v| (v - (-1.0)).abs() < f32::EPSILON)
    );
    let trailing_offset = (2 + num_audio_tokens) * TEST_AUDIO_HIDDEN_SIZE;
    assert!(
        prompt_hidden[trailing_offset..]
            .iter()
            .all(|&v| (v - (-1.0)).abs() < f32::EPSILON)
    );
    // Audio positions (2..2 + num_audio_tokens) must equal the projected AudioEncoder embeddings.
    assert_eq!(
        &prompt_hidden[2 * TEST_AUDIO_HIDDEN_SIZE..trailing_offset],
        embeddings.as_slice()
    );
}
