// verification-level: V5
//! Integration test for `L115.B.1`: GPU multimodal `prefill_plan_with_media` invokes
//! `assemble_prompt_plan_embeddings_gpu`, synchronizes GPU `MlaKvCache`/`GqaKvCache` (`gpu_kv_seq_len == plan.len()`),
//! and produces 8 decode tokens matching CPU reference within `< 1e-4` while distinguishing different images.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    SessionState,
    decode::decode_step,
    prefill::{
        gpu_multimodal_assemble_call_count, gpu_multimodal_llm_prefill_call_count, prefill_plan,
        prefill_plan_with_media,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{LayerState, Model},
    modules::vision::VisionPatchProjector,
};
use flm_ops::CpuDevice;
use flm_tokenizer::{
    MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
    PromptPlan,
};

const SEED_MODEL: u64 = 0x115B_1001_CAFE_BEEF;
const TEST_DIGEST_IMG: [u8; 32] = [0x42_u8; 32];
const TEST_DIGEST_AUD: [u8; 32] = [0x43_u8; 32];
const TEST_DIGEST_VID: [u8; 32] = [0x44_u8; 32];
const PATCH_SIZE: usize = 14;
const AUDIO_SAMPLE_RATE: usize = 16_000;
const AUDIO_HOP_LENGTH: usize = 160;
const LOGIT_PARITY_TOL: f32 = 1e-4;
const MODALITY_SENSITIVITY_FLOOR: f32 = 1e-3;
const DECODE_STEPS: usize = 8;

fn build_test_multimodal_model() -> (Model, bool) {
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("parse TinyModelSpec config");
    let (device, is_gpu): (Arc<dyn gpu_compute::ComputeDevice>, bool) =
        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => (Arc::new(ctx), true),
            Err(err) => {
                tracing::warn!("Vulkan unavailable ({err}); falling back to CpuDevice");
                (Arc::new(CpuDevice::new()), false)
            }
        };
    let hidden = cfg.hidden_size;
    let mut model = build_seeded_random_model(device, &cfg, SEED_MODEL);
    for layer in &mut model.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &mut layer.mlp {
            for expert in &mut moe.experts {
                expert.up_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.up_proj.in_features,
                    expert.up_proj.out_features,
                    expert.up_proj.group_size,
                );
                expert.gate_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features,
                    expert.gate_proj.group_size,
                );
                expert.down_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.down_proj.in_features,
                    expert.down_proj.out_features,
                    expert.down_proj.group_size,
                );
            }
        }
    }
    let patch_dim = PATCH_SIZE * PATCH_SIZE * 3;
    let weights: Vec<f32> = (0..(hidden * patch_dim))
        .map(|i| {
            let rem = match u16::try_from((i * 17 + 5) % 97).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 48.0) * 0.01
        })
        .collect();
    let bias: Vec<f32> = (0..hidden)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            i_f32 * 0.02
        })
        .collect();
    let projector = VisionPatchProjector::new(PATCH_SIZE, hidden, weights, Some(bias))
        .expect("build VisionPatchProjector");
    (model.with_vision_projector(projector), is_gpu)
}

fn build_image_prompt_plan() -> PromptPlan {
    let grid = MediaGrid::new(1, 2, 2);
    let slot = MediaSlot::new(
        TEST_DIGEST_IMG,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(TEST_DIGEST_IMG),
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..4 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    PromptPlan::new(vec![11, 22, 33, 44], segments, vec![slot], positions)
}

fn verify_kv_cache_synced(state: &SessionState, expected_len: usize) {
    for layer_state in &state.model_state.layers {
        match layer_state {
            LayerState::Mla(kv) => {
                assert_eq!(
                    kv.len(),
                    expected_len,
                    "MLA KV cache seq_len must equal plan.len()"
                );
                assert!(
                    kv.device_buffer().is_some(),
                    "MLA KV device_buffer must be synced"
                );
            }
            LayerState::Gqa(kv) => {
                assert_eq!(
                    kv.len(),
                    expected_len,
                    "GQA KV cache seq_len must equal plan.len()"
                );
                assert!(
                    kv.device_buffer().is_some(),
                    "GQA KV device_buffer must be synced"
                );
            }
            LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
        }
    }
}

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| {
            u32::try_from(idx).expect("vocab index fits in u32")
        })
}

#[test]
fn test_gpu_multimodal_prefill_and_decode_sync() {
    let _guard = flm_testkit::gpu::serial_guard();
    flm_quant::set_force_scalar_float_matmul(true);
    let (model, is_gpu) = build_test_multimodal_model();
    let plan = build_image_prompt_plan();
    let hidden_dim = model.config.hidden_size;

    // Distinct image embeddings (4 tokens * hidden_dim floats)
    let media_len = 4 * hidden_dim;
    let img_a: Vec<f32> = (0..media_len)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.13).sin() * 1.5
        })
        .collect();
    let img_b: Vec<f32> = (0..media_len)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.29).cos() * -1.8
        })
        .collect();

    // 1. GPU session (`state.force_cpu == false`)
    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    gpu_state.set_cpu_logits_required(true);
    let before_calls = gpu_multimodal_assemble_call_count();
    let before_gpu_llm = gpu_multimodal_llm_prefill_call_count();
    let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[img_a.as_slice()],
        &mut gpu_state,
        None,
        &mut gpu_logits,
    )
    .expect("GPU prefill_plan_with_media failed");
    let after_calls = gpu_multimodal_assemble_call_count();
    let after_gpu_llm = gpu_multimodal_llm_prefill_call_count();
    assert!(
        after_calls > before_calls,
        "expected assemble_prompt_plan_embeddings_gpu to be invoked"
    );
    if is_gpu {
        assert!(
            after_gpu_llm > before_gpu_llm,
            "expected prefill_plan_with_media to keep LLM transformer prefill GPU-resident (L180.E)"
        );
        assert!(
            gpu_state.gpu_state.is_some(),
            "GPU decode state must be initialized on Vulkan device"
        );
        assert!(
            !gpu_state.force_cpu,
            "GPU session must stay on GPU after multimodal prefill"
        );
    }

    verify_kv_cache_synced(&gpu_state, plan.len());

    // 2. CPU reference session (`state.force_cpu == true`)
    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[img_a.as_slice()],
        &mut cpu_state,
        None,
        &mut cpu_logits,
    )
    .expect("CPU prefill_plan_with_media failed");

    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() < LOGIT_PARITY_TOL,
            "prefill logit mismatch: gpu={g} vs cpu={c}"
        );
    }

    // 3. Decode 8 tokens on both GPU and CPU sessions and verify `< 1e-4` logit parity
    let mut gpu_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut cpu_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut sampled_gpu_token = argmax_token(&gpu_logits);
    let mut expected_cpu_token = argmax_token(&cpu_logits);

    for step_idx in 0..DECODE_STEPS {
        gpu_tokens.push(sampled_gpu_token);
        cpu_tokens.push(expected_cpu_token);
        decode_step(&model, sampled_gpu_token, &mut gpu_state, &mut gpu_logits)
            .expect("GPU decode_step failed");
        decode_step(&model, expected_cpu_token, &mut cpu_state, &mut cpu_logits)
            .expect("CPU decode_step failed");
        if is_gpu {
            assert!(
                !gpu_state.force_cpu,
                "GPU decode step {step_idx} must not fall back to CPU"
            );
        }
        for (i, (g, c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
            assert!(
                (g - c).abs() < LOGIT_PARITY_TOL,
                "decode step {step_idx} vocab[{i}] mismatch: gpu={g} vs cpu={c}"
            );
        }
        sampled_gpu_token = argmax_token(&gpu_logits);
        expected_cpu_token = argmax_token(&cpu_logits);
    }
    assert_eq!(gpu_tokens, cpu_tokens);

    // 4. Verify distinct image `img_b` produces distinct output logits / trajectory
    let mut gpu_state_b = SessionState::for_model(&model);
    gpu_state_b.force_cpu = false;
    let mut gpu_logits_b = vec![0.0_f32; model.config.vocab_size];
    prefill_plan_with_media(
        &model,
        &plan,
        &[img_b.as_slice()],
        &mut gpu_state_b,
        None,
        &mut gpu_logits_b,
    )
    .expect("GPU prefill image B failed");
    let max_logit_diff = gpu_logits
        .iter()
        .zip(gpu_logits_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_logit_diff > MODALITY_SENSITIVITY_FLOOR,
        "distinct images must produce distinct prefill logits (max_logit_diff={max_logit_diff})"
    );
    flm_quant::set_force_scalar_float_matmul(false);
}

fn build_ppm_image(width: usize, height: usize, seed: usize) -> Vec<u8> {
    let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
    for i in 0..(width * height * 3) {
        ppm.push(u8::try_from((i * 31 + seed) % 251).expect("pixel byte fits in u8"));
    }
    ppm
}

fn build_mp4_two_bmp_frames(seed: u8) -> Vec<u8> {
    let make_bmp_4x2 = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut bmp = vec![0u8; 54 + 24];
        let bmp_len = u32::try_from(bmp.len()).expect("bmp len fits in u32");
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&bmp_len.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&4i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        for row in 0..2 {
            for x in 0..4 {
                let off = 54 + row * 12 + x * 3;
                bmp[off] = b;
                bmp[off + 1] = g;
                bmp[off + 2] = r;
            }
        }
        bmp
    };
    let frame0 = make_bmp_4x2(seed.wrapping_add(200), 30, 40);
    let frame1 = make_bmp_4x2(40, seed.wrapping_add(180), 50);

    let ftyp_len = 16usize;
    let stsz_len = 20 + 8;
    let stco_len = 16 + 8;
    let stbl_len = 8 + stsz_len + stco_len;
    let moov_len = 8 + stbl_len;
    let mdat_offset = ftyp_len + moov_len;
    let f0_len = u32::try_from(frame0.len()).expect("f0_len fits in u32");
    let f1_len = u32::try_from(frame1.len()).expect("f1_len fits in u32");
    let sample0_offset = u32::try_from(mdat_offset + 8).expect("sample0_offset fits in u32");
    let sample1_offset = sample0_offset + f0_len;

    let mut mp4 = Vec::new();
    mp4.extend_from_slice(
        &u32::try_from(ftyp_len)
            .expect("ftyp_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"ftypisom\x00\x00\x02\x00");
    mp4.extend_from_slice(
        &u32::try_from(moov_len)
            .expect("moov_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"moov");
    mp4.extend_from_slice(
        &u32::try_from(stbl_len)
            .expect("stbl_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stbl");
    mp4.extend_from_slice(
        &u32::try_from(stsz_len)
            .expect("stsz_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stsz");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&2u32.to_be_bytes());
    mp4.extend_from_slice(&f0_len.to_be_bytes());
    mp4.extend_from_slice(&f1_len.to_be_bytes());
    mp4.extend_from_slice(
        &u32::try_from(stco_len)
            .expect("stco_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stco");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&2u32.to_be_bytes());
    mp4.extend_from_slice(&sample0_offset.to_be_bytes());
    mp4.extend_from_slice(&sample1_offset.to_be_bytes());
    let mdat_len = 8 + f0_len + f1_len;
    mp4.extend_from_slice(&mdat_len.to_be_bytes());
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(&frame0);
    mp4.extend_from_slice(&frame1);
    mp4
}

#[test]
fn test_gpu_multimodal_dynamic_image_audio_video_prefill_and_decode_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    flm_quant::set_force_scalar_float_matmul(true);
    let (model, is_gpu) = build_test_multimodal_model();
    let img_grid = MediaGrid::new(1, 2, 2);
    let aud_grid = MediaGrid::new(4, 1, 1);
    let vid_grid = MediaGrid::new(1, 1, 2);

    let img_bytes_a = build_ppm_image(2 * PATCH_SIZE, 2 * PATCH_SIZE, 17);
    let img_bytes_b = build_ppm_image(2 * PATCH_SIZE, 2 * PATCH_SIZE, 139);

    // 16 frames of mel spectrogram -> 4 tokens after 2x stride-2 Conv1d layers
    let pcm_samples = 15 * AUDIO_HOP_LENGTH;
    let sample_rate_f32 = f32::from(match u16::try_from(AUDIO_SAMPLE_RATE).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 16_000,
    });
    let aud_bytes_a: Vec<u8> = (0..pcm_samples)
        .flat_map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let t = i_f32 / sample_rate_f32;
            let sample = (t * 440.0 * std::f32::consts::TAU).sin() * 0.8;
            sample.to_le_bytes()
        })
        .collect();

    let vid_bytes_a = build_mp4_two_bmp_frames(11);

    let build_plan = |img: &[u8], aud: &[u8], vid: &[u8]| -> PromptPlan {
        let slots = vec![
            MediaSlot::new(
                TEST_DIGEST_IMG,
                MediaKind::Image,
                img_grid,
                MediaSource::Bytes(img.to_vec()),
            ),
            MediaSlot::new(
                TEST_DIGEST_AUD,
                MediaKind::Audio,
                aud_grid,
                MediaSource::Bytes(aud.to_vec()),
            ),
            MediaSlot::new(
                TEST_DIGEST_VID,
                MediaKind::Video,
                vid_grid,
                MediaSource::Bytes(vid.to_vec()),
            ),
        ];
        let segments = vec![
            PlanSegment::Text { ids: 0..2 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid: img_grid,
            },
            PlanSegment::Text { ids: 2..3 },
            PlanSegment::Media {
                slot: MediaSlotId::new(1),
                kind: MediaKind::Audio,
                grid: aud_grid,
            },
            PlanSegment::Text { ids: 3..4 },
            PlanSegment::Media {
                slot: MediaSlotId::new(2),
                kind: MediaKind::Video,
                grid: vid_grid,
            },
            PlanSegment::Text { ids: 4..6 },
        ];
        let positions = PositionPlan::compute_mrope(&segments);
        PromptPlan::new(vec![5, 10, 15, 20, 25, 30], segments, slots, positions)
    };

    let plan_a = build_plan(&img_bytes_a, &aud_bytes_a, &vid_bytes_a);

    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    gpu_state.set_cpu_logits_required(true);
    let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan(&model, &plan_a, &mut gpu_state, None, &mut gpu_logits)
        .expect("GPU dynamic 3-modality prefill_plan failed");

    if is_gpu {
        assert!(gpu_state.gpu_state.is_some());
        assert!(!gpu_state.force_cpu);
    }
    verify_kv_cache_synced(&gpu_state, plan_a.len());

    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
    prefill_plan(&model, &plan_a, &mut cpu_state, None, &mut cpu_logits)
        .expect("CPU dynamic 3-modality prefill_plan failed");

    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() < LOGIT_PARITY_TOL,
            "3-modality prefill logit mismatch: gpu={g} vs cpu={c}"
        );
    }

    let mut next_tok = argmax_token(&gpu_logits);
    for step_idx in 0..DECODE_STEPS {
        decode_step(&model, next_tok, &mut gpu_state, &mut gpu_logits)
            .expect("GPU 3-modality decode_step failed");
        decode_step(&model, next_tok, &mut cpu_state, &mut cpu_logits)
            .expect("CPU 3-modality decode_step failed");
        for (i, (g, c)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
            assert!(
                (g - c).abs() < LOGIT_PARITY_TOL,
                "3-modality decode step {step_idx} vocab[{i}] mismatch: gpu={g} vs cpu={c}"
            );
        }
        next_tok = argmax_token(&gpu_logits);
    }

    // Perturbing the inline image payload in the 3-modality plan must change GPU prefill logits
    let plan_b = build_plan(&img_bytes_b, &aud_bytes_a, &vid_bytes_a);
    let mut gpu_state_b = SessionState::for_model(&model);
    gpu_state_b.force_cpu = false;
    let mut gpu_logits_b = vec![0.0_f32; model.config.vocab_size];
    prefill_plan(&model, &plan_b, &mut gpu_state_b, None, &mut gpu_logits_b)
        .expect("GPU 3-modality prefill_plan B failed");
    let diff = gpu_logits
        .iter()
        .zip(gpu_logits_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff > MODALITY_SENSITIVITY_FLOOR,
        "perturbing inline image in 3-modality plan must alter GPU logits (diff={diff})"
    );
    flm_quant::set_force_scalar_float_matmul(false);
}
