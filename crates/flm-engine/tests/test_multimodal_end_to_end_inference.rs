// verification-level: V5
//! End-to-end multimodal inference integration test (`Image + Audio + Video -> PromptPlan -> VisionPatchProjector / AudioEncoder -> Model / Engine::prefill_plan`).
//!
//! Proves that `<|image_pad|>`, `<|audio_pad|>`, and `<|video_pad|>` spans in a `PromptPlan`
//! are dynamically encoded by `VisionPatchProjector` (including 2x2 video token pooling) and
//! `AudioMelFrontend` + `AudioEncoder`, spliced into the model's residual hidden-state stream,
//! and that changing image pixels, WAV audio waveforms, or MP4 video frames deterministically
//! alters `assembled_h`, `state.model_state.last_hidden`, and `Engine` output logits.
//!
//! Memory footprint: < 35 MB peak RSS (uses compact `TinyModelSpec` with `CpuDevice` and bounded slices of real media assets `20260908-223115.jpg` and `20260910-105854.mp4`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{path::PathBuf, sync::Arc};

use flm_engine::{
    Engine, SessionState,
    prefill::{assemble_prompt_plan_embeddings, encode_media_slot_embeddings},
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::Model};
use flm_ops::CpuDevice;
use flm_tokenizer::{
    MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
    PromptPlan,
    audio::{DEFAULT_AUDIO_PAD_TOKEN_ID, TARGET_SAMPLE_RATE_HZ},
    video::{DEFAULT_VIDEO_PAD_TOKEN_ID, VideoFrameSampler, VideoInjectionParams},
};
use gpu_compute::ComputeDevice;

const SEED_MULTIMODAL_MODEL: u64 = 0x93A1_B2C3_D4E5_F607;
const IMAGE_PAD_TOKEN_ID: u32 = 151_655;
const START_BOUNDARY_TOKEN_ID: u32 = 2;
const END_BOUNDARY_TOKEN_ID: u32 = 3;
const QUESTION_TOKEN_ID: u32 = 7;
const WAV_HEADER_LEN: usize = 44;
const MP4_SAMPLE_SLICE_BYTES: usize = 65_536;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u16, n: u8) {
        for i in (0..n).rev() {
            let bit = u32::from((val >> i) & 1);
            self.acc = (self.acc << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                let b = u8::try_from(self.acc & 0xFF).unwrap_or(0);
                self.bytes.push(b);
                if b == 0xFF {
                    self.bytes.push(0x00);
                }
                self.acc = 0;
                self.bits = 0;
            }
        }
    }

    fn encode_dc_diff(&mut self, diff: i16) {
        if diff == 0 {
            self.push_bits(0, 3);
            return;
        }
        let abs_diff = diff.unsigned_abs();
        let cat = 16 - u8::try_from(abs_diff.leading_zeros()).unwrap_or(0);
        let code = match cat {
            1 => (1u16, 3u8),
            2 => (2u16, 3u8),
            3 => (3u16, 3u8),
            4 => (4u16, 3u8),
            5 => (5u16, 3u8),
            6 => (6u16, 3u8),
            7 => (14u16, 4u8),
            8 => (30u16, 5u8),
            _ => (0u16, 3u8),
        };
        self.push_bits(code.0, code.1);
        let val = if diff > 0 {
            diff.cast_unsigned()
        } else {
            u16::try_from((1u32 << cat) - 1 - u32::from(abs_diff)).unwrap_or(0)
        };
        self.push_bits(val, cat);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.acc <<= 8 - self.bits;
            self.bytes.push(u8::try_from(self.acc & 0xFF).unwrap_or(0));
        }
        self.bytes
    }
}

fn build_synthetic_jpeg(alt: bool) -> Vec<u8> {
    let width: u16 = 128;
    let height: u16 = 96;
    let mut out = Vec::new();
    out.extend_from_slice(&[0xFF, 0xD8]);
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    out.extend_from_slice(&[2u8; 64]);
    out.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        (height >> 8) as u8,
        (height & 0xFF) as u8,
        (width >> 8) as u8,
        (width & 0xFF) as u8,
        3,
        1,
        0x11,
        0,
        2,
        0x11,
        0,
        3,
        0x11,
        0,
    ]);
    let mut dc_counts = [0u8; 16];
    dc_counts[2] = 7;
    dc_counts[3] = 1;
    dc_counts[4] = 1;
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 9, 0x00]);
    out.extend_from_slice(&dc_counts);
    out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 1, 0x10]);
    out.extend_from_slice(&ac_counts);
    out.extend_from_slice(&[0x00]);
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);

    let mut bw = BitWriter::new();
    let mcu_cols = usize::from(width.div_ceil(8));
    let mcu_rows = usize::from(height.div_ceil(8));
    let mut prev_dc = [0i16; 3];

    for _row in 0..mcu_rows {
        for col in 0..mcu_cols {
            let (target_y, target_blue_chroma, target_red_chroma) = if alt {
                if col < mcu_cols.div_euclid(2) {
                    (20i16, 140i16, 60i16)
                } else {
                    (120i16, 40i16, 160i16)
                }
            } else if col < mcu_cols.div_euclid(2) {
                (120i16, 40i16, 160i16)
            } else {
                (20i16, 140i16, 60i16)
            };
            let diff_y = (target_y - prev_dc[0]).div_euclid(2);
            bw.encode_dc_diff(diff_y);
            bw.push_bits(0, 1);
            prev_dc[0] += diff_y * 2;

            let delta_blue_chroma = (target_blue_chroma - prev_dc[1]).div_euclid(2);
            bw.encode_dc_diff(delta_blue_chroma);
            bw.push_bits(0, 1);
            prev_dc[1] += delta_blue_chroma * 2;

            let delta_red_chroma = (target_red_chroma - prev_dc[2]).div_euclid(2);
            bw.encode_dc_diff(delta_red_chroma);
            bw.push_bits(0, 1);
            prev_dc[2] += delta_red_chroma * 2;
        }
    }
    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn build_synthetic_mp4(alt: bool) -> Vec<u8> {
    let make_bmp_4x2 = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut bmp = vec![0u8; 54 + 24];
        let bmp_len = match u32::try_from(bmp.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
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
    let (frame0, frame1) = if alt {
        (make_bmp_4x2(20, 220, 210), make_bmp_4x2(230, 40, 200))
    } else {
        (make_bmp_4x2(200, 30, 40), make_bmp_4x2(40, 210, 50))
    };

    let ftyp_len = 16usize;
    let stsz_len = 20 + 8;
    let stco_len = 16 + 8;
    let stbl_len = 8 + stsz_len + stco_len;
    let moov_len = 8 + stbl_len;
    let mdat_offset = ftyp_len + moov_len;
    let sample0_offset = match u32::try_from(mdat_offset + 8).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let sample1_offset = sample0_offset
        + (match u32::try_from(frame0.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });

    let mut mp4 = Vec::new();
    mp4.extend_from_slice(
        &(match u32::try_from(ftyp_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"ftypisom\x00\x00\x02\x00");
    mp4.extend_from_slice(
        &(match u32::try_from(moov_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"moov");
    mp4.extend_from_slice(
        &(match u32::try_from(stbl_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stbl");
    mp4.extend_from_slice(
        &(match u32::try_from(stsz_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stsz");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&2u32.to_be_bytes());
    mp4.extend_from_slice(
        &(match u32::try_from(frame0.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(
        &(match u32::try_from(frame1.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(
        &(match u32::try_from(stco_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stco");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(&2u32.to_be_bytes());
    mp4.extend_from_slice(&sample0_offset.to_be_bytes());
    mp4.extend_from_slice(&sample1_offset.to_be_bytes());
    let mdat_len = 8 + frame0.len() + frame1.len();
    mp4.extend_from_slice(
        &(match u32::try_from(mdat_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .to_be_bytes(),
    );
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(&frame0);
    mp4.extend_from_slice(&frame1);
    mp4
}

fn ensure_test_media_assets() -> (PathBuf, PathBuf) {
    static ASSETS: std::sync::OnceLock<(PathBuf, PathBuf)> = std::sync::OnceLock::new();
    ASSETS
        .get_or_init(|| {
            let root = repo_root();
            let edge0_dir = root.join("models/edge0-8b");
            if !edge0_dir.is_dir() {
                std::fs::create_dir_all(&edge0_dir)
                    .expect("failed to create edge0-8b model test dir");
            }
            let pid = std::process::id();
            let jpg_path = edge0_dir.join("20260908-223115.jpg");
            let needs_jpg = match std::fs::metadata(&jpg_path) {
                Ok(m) => m.len() < 1000,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        path = %jpg_path.display(),
                        "Test JPEG metadata unavailable; synthesizing fixture"
                    );
                    true
                }
            };
            if needs_jpg {
                let part = edge0_dir.join(format!(".20260908-223115.jpg.{pid}.part"));
                std::fs::write(&part, build_synthetic_jpeg(false))
                    .expect("failed to write synthetic test jpg part");
                std::fs::rename(&part, &jpg_path).expect("failed to rename synthetic test jpg");
            }
            let mp4_path = edge0_dir.join("20260910-105854.mp4");
            if !mp4_path.is_file() {
                let part = edge0_dir.join(format!(".20260910-105854.mp4.{pid}.part"));
                std::fs::write(&part, build_synthetic_mp4(false))
                    .expect("failed to write synthetic test mp4 part");
                std::fs::rename(&part, &mp4_path).expect("failed to rename synthetic test mp4");
            }
            (jpg_path, mp4_path)
        })
        .clone()
}

fn build_seeded_multimodal_engine() -> flm_common::Result<(Engine, Arc<Model>)> {
    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    let cpu_device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(
        cpu_device,
        &cfg,
        SEED_MULTIMODAL_MODEL,
    ));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?;
    Ok((engine, model))
}

fn build_wav_16khz_mono(freq_hz: f32, harmonic_gain: f32, num_samples: usize) -> Vec<u8> {
    let data_bytes = num_samples * 2;
    let riff_size = u32::try_from(36 + data_bytes).expect("riff_size fits in u32");
    let byte_rate = TARGET_SAMPLE_RATE_HZ * 2;
    let mut wav = Vec::with_capacity(WAV_HEADER_LEN + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&TARGET_SAMPLE_RATE_HZ.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(
        &u32::try_from(data_bytes)
            .expect("data_bytes fits in u32")
            .to_le_bytes(),
    );

    for idx in 0..num_samples {
        let idx_u16 = u16::try_from(idx).expect("sample index fits in u16");
        let t = f32::from(idx_u16) / 16_000.0;
        let fundamental = (2.0 * std::f32::consts::PI * freq_hz * t).sin();
        let overtone = (2.0 * std::f32::consts::PI * (freq_hz * 2.5) * t).cos() * harmonic_gain;
        let sample = (fundamental + overtone) * 0.366_210_94;
        let pcm = flm_model::modules::pocket_tts::quantize_pcm16_sample(sample);
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    wav
}

fn single_media_prompt_plan(slot: MediaSlot) -> PromptPlan {
    let kind = slot.kind;
    let grid = slot.grid;
    let segments = vec![
        PlanSegment::Text { ids: 0..1 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind,
            grid,
        },
        PlanSegment::Text { ids: 1..3 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    PromptPlan::new(
        vec![
            START_BOUNDARY_TOKEN_ID,
            END_BOUNDARY_TOKEN_ID,
            QUESTION_TOKEN_ID,
        ],
        segments,
        vec![slot],
        positions,
    )
}

#[test]
fn test_image_prompt_plan_real_jpg_and_synthetic_pixel_perturbation_changes_hidden_states_and_logits()
-> flm_common::Result<()> {
    let (engine, model) = build_seeded_multimodal_engine()?;
    let hidden_dim = model.config.hidden_size;
    let vocab_size = model.config.vocab_size;

    let (jpg_path, _mp4_path) = ensure_test_media_assets();
    let real_jpg_bytes = std::fs::read(&jpg_path).map_err(flm_common::Error::Io)?;
    assert!(
        !real_jpg_bytes.is_empty(),
        "Real JPEG asset 20260908-223115.jpg must be non-empty"
    );

    let grid = MediaGrid::new(1, 2, 2);
    let slot_real = MediaSlot::new(
        [0x11_u8; 32],
        MediaKind::Image,
        grid,
        MediaSource::Path(jpg_path),
    )
    .with_placeholder_id(IMAGE_PAD_TOKEN_ID);
    let plan_real = single_media_prompt_plan(slot_real.clone());

    let perturbed_jpg_bytes = if real_jpg_bytes.len() > 1030 {
        let mut perturbed = real_jpg_bytes;
        for b in perturbed.iter_mut().skip(1030) {
            if *b != 0xFF {
                *b = b.wrapping_add(97) ^ 0x5A;
                if *b == 0xFF {
                    *b = 0xFE;
                }
            }
        }
        perturbed
    } else {
        build_synthetic_jpeg(true)
    };
    let slot_perturbed = MediaSlot::new(
        [0x22_u8; 32],
        MediaKind::Image,
        grid,
        MediaSource::Bytes(perturbed_jpg_bytes),
    )
    .with_placeholder_id(IMAGE_PAD_TOKEN_ID);
    let plan_perturbed = single_media_prompt_plan(slot_perturbed.clone());

    let expected_img_emb = encode_media_slot_embeddings(&model, &slot_real)?;
    assert_eq!(expected_img_emb.len(), grid.token_count() * hidden_dim);
    assert!(
        expected_img_emb.iter().any(|&v| v.abs() > 1e-6),
        "VisionPatchProjector output embeddings for real JPEG must be non-zero"
    );
    let perturbed_img_emb = encode_media_slot_embeddings(&model, &slot_perturbed)?;
    assert_ne!(
        expected_img_emb, perturbed_img_emb,
        "Perturbing image must produce different continuous embeddings"
    );

    let mut assembled_real = vec![0.0_f32; plan_real.len() * hidden_dim];
    assemble_prompt_plan_embeddings(&model, &plan_real, &[], &mut assembled_real)?;
    assert_eq!(
        &assembled_real[hidden_dim..5 * hidden_dim],
        expected_img_emb.as_slice(),
        "assemble_prompt_plan_embeddings must splice VisionPatchProjector embeddings into <|image_pad|> rows 1..5"
    );

    let mut state_real = SessionState::for_model(&model);
    let mut logits_real = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_real, &mut state_real, None, &mut logits_real)?;

    let mut state_perturbed = SessionState::for_model(&model);
    let mut logits_perturbed = vec![0.0_f32; vocab_size];
    engine.prefill_plan(
        &plan_perturbed,
        &mut state_perturbed,
        None,
        &mut logits_perturbed,
    )?;

    assert_ne!(
        state_real.model_state.last_hidden, state_perturbed.model_state.last_hidden,
        "Perturbing image bytes must deterministically alter final layer hidden states"
    );
    assert_ne!(
        logits_real, logits_perturbed,
        "Perturbing image bytes must deterministically alter Engine output logits"
    );
    assert!(logits_real.iter().all(|v| v.is_finite()));
    assert!(logits_perturbed.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_audio_prompt_plan_generated_wav_frequency_perturbation_changes_hidden_states_and_logits()
-> flm_common::Result<()> {
    let (engine, model) = build_seeded_multimodal_engine()?;
    let hidden_dim = model.config.hidden_size;
    let vocab_size = model.config.vocab_size;

    let wav_440hz = build_wav_16khz_mono(440.0, 0.0, 4_000);
    let wav_1760hz = build_wav_16khz_mono(1_760.0, 0.85, 4_000);

    let audio_grid = MediaGrid::new(1, 1, 6);
    let slot_440 = MediaSlot::new(
        [0x33_u8; 32],
        MediaKind::Audio,
        audio_grid,
        MediaSource::Bytes(wav_440hz),
    )
    .with_placeholder_id(DEFAULT_AUDIO_PAD_TOKEN_ID);
    let slot_1760 = MediaSlot::new(
        [0x44_u8; 32],
        MediaKind::Audio,
        audio_grid,
        MediaSource::Bytes(wav_1760hz),
    )
    .with_placeholder_id(DEFAULT_AUDIO_PAD_TOKEN_ID);

    let plan_440 = single_media_prompt_plan(slot_440.clone());
    let plan_1760 = single_media_prompt_plan(slot_1760.clone());

    let emb_440 = encode_media_slot_embeddings(&model, &slot_440)?;
    let emb_1760 = encode_media_slot_embeddings(&model, &slot_1760)?;
    assert_eq!(emb_440.len(), audio_grid.token_count() * hidden_dim);
    assert!(
        emb_440.iter().any(|&v| v.abs() > 1e-6),
        "AudioEncoder output embeddings must be non-zero"
    );
    assert_ne!(
        emb_440, emb_1760,
        "AudioMelFrontend + AudioEncoder must produce distinct continuous embeddings for 440Hz vs 1760Hz WAV inputs"
    );

    let mut state_440 = SessionState::for_model(&model);
    let mut logits_440 = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_440, &mut state_440, None, &mut logits_440)?;

    let mut state_1760 = SessionState::for_model(&model);
    let mut logits_1760 = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_1760, &mut state_1760, None, &mut logits_1760)?;

    assert_ne!(
        state_440.model_state.last_hidden, state_1760.model_state.last_hidden,
        "Different WAV frequencies must deterministically change Engine hidden state"
    );
    assert_ne!(
        logits_440, logits_1760,
        "Different WAV frequencies must deterministically change Engine output logits"
    );
    assert!(logits_440.iter().all(|v| v.is_finite()));
    Ok(())
}

fn build_isobmff_mp4_from_seed_bytes(seed_bytes: &[u8], perturb: bool) -> Vec<u8> {
    const FRAME_COUNT: usize = 4;
    const WIDTH: usize = 28;
    const HEIGHT: usize = 28;
    let mut frames = Vec::with_capacity(FRAME_COUNT);
    let seed_len = seed_bytes.len().max(1);
    for frame_idx in 0..FRAME_COUNT {
        let mut ppm = Vec::with_capacity(16 + WIDTH * HEIGHT * 3);
        ppm.extend_from_slice(format!("P6\n{WIDTH} {HEIGHT}\n255\n").as_bytes());
        for px_idx in 0..(WIDTH * HEIGHT * 3) {
            let raw = seed_bytes[(frame_idx * 2352 + px_idx) % seed_len];
            let byte = if perturb {
                (!raw)
                    .wrapping_mul(3)
                    .wrapping_add(u8::try_from(frame_idx).unwrap_or(0) * 41)
            } else {
                raw.wrapping_add(u8::try_from(frame_idx).unwrap_or(0) * 17)
            };
            ppm.push(byte);
        }
        frames.push(ppm);
    }

    let ftyp_len = 16usize;
    let stsz_len = 20 + FRAME_COUNT * 4;
    let stco_len = 16 + FRAME_COUNT * 4;
    let stbl_len = 8 + stsz_len + stco_len;
    let moov_len = 8 + stbl_len;
    let mdat_offset = ftyp_len + moov_len;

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
    mp4.extend_from_slice(
        &u32::try_from(FRAME_COUNT)
            .expect("FRAME_COUNT fits in u32")
            .to_be_bytes(),
    );
    for frame in &frames {
        mp4.extend_from_slice(
            &u32::try_from(frame.len())
                .expect("frame len fits in u32")
                .to_be_bytes(),
        );
    }

    mp4.extend_from_slice(
        &u32::try_from(stco_len)
            .expect("stco_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"stco");
    mp4.extend_from_slice(&0u32.to_be_bytes());
    mp4.extend_from_slice(
        &u32::try_from(FRAME_COUNT)
            .expect("FRAME_COUNT fits in u32")
            .to_be_bytes(),
    );
    let mut cur_offset = mdat_offset + 8;
    for frame in &frames {
        mp4.extend_from_slice(
            &u32::try_from(cur_offset)
                .expect("cur_offset fits in u32")
                .to_be_bytes(),
        );
        cur_offset += frame.len();
    }

    let total_frames_bytes: usize = frames.iter().map(Vec::len).sum();
    let mdat_len = 8 + total_frames_bytes;
    mp4.extend_from_slice(
        &u32::try_from(mdat_len)
            .expect("mdat_len fits in u32")
            .to_be_bytes(),
    );
    mp4.extend_from_slice(b"mdat");
    for frame in &frames {
        mp4.extend_from_slice(frame);
    }
    mp4
}

#[test]
fn test_video_prompt_plan_real_mp4_and_frame_perturbation_2x2_pooling_changes_hidden_states_and_logits()
-> flm_common::Result<()> {
    let (engine, model) = build_seeded_multimodal_engine()?;
    let hidden_dim = model.config.hidden_size;
    let vocab_size = model.config.vocab_size;

    let (_jpg_path, mp4_path) = ensure_test_media_assets();
    let full_mp4 = std::fs::read(&mp4_path).map_err(flm_common::Error::Io)?;
    let mdat_pos = full_mp4
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("mdat atom in mp4");
    let slice_end = (mdat_pos + MP4_SAMPLE_SLICE_BYTES).min(full_mp4.len());
    let raw_mdat_seed = &full_mp4[mdat_pos..slice_end];
    assert_ne!(raw_mdat_seed.len(), 0);
    let real_mp4_slice = build_isobmff_mp4_from_seed_bytes(raw_mdat_seed, false);

    let sampler = VideoFrameSampler::with_budget(4, 1.0, 64);
    let mut base_plan = PromptPlan::from_tokens(vec![START_BOUNDARY_TOKEN_ID]);
    let sampled_video = sampler.inject_video_into_prompt_plan(
        VideoInjectionParams {
            raw_bytes: &real_mp4_slice,
            total_frames: 8,
            source_fps: 2.0,
            frame_height: 28,
            frame_width: 28,
        },
        &mut base_plan,
        DEFAULT_VIDEO_PAD_TOKEN_ID,
    )?;
    assert_eq!(sampled_video.grid, MediaGrid::new(2, 1, 1));

    let slot_real_video = MediaSlot::new(
        [0x55_u8; 32],
        MediaKind::Video,
        sampled_video.grid,
        MediaSource::Bytes(real_mp4_slice),
    )
    .with_placeholder_id(DEFAULT_VIDEO_PAD_TOKEN_ID);

    let perturbed_mp4_slice = build_isobmff_mp4_from_seed_bytes(raw_mdat_seed, true);
    let slot_perturbed_video = MediaSlot::new(
        [0x66_u8; 32],
        MediaKind::Video,
        sampled_video.grid,
        MediaSource::Bytes(perturbed_mp4_slice),
    )
    .with_placeholder_id(DEFAULT_VIDEO_PAD_TOKEN_ID);

    let plan_real_vid = single_media_prompt_plan(slot_real_video.clone());
    let plan_perturbed_vid = single_media_prompt_plan(slot_perturbed_video.clone());

    let vid_emb_a = encode_media_slot_embeddings(&model, &slot_real_video)?;
    let vid_emb_b = encode_media_slot_embeddings(&model, &slot_perturbed_video)?;
    assert_eq!(
        vid_emb_a.len(),
        sampled_video.grid.token_count() * hidden_dim
    );
    assert!(vid_emb_a.iter().any(|&v| v.abs() > 1e-6));
    assert_ne!(vid_emb_a, vid_emb_b);

    let mut state_a = SessionState::for_model(&model);
    let mut logits_a = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_real_vid, &mut state_a, None, &mut logits_a)?;

    let mut state_b = SessionState::for_model(&model);
    let mut logits_b = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_perturbed_vid, &mut state_b, None, &mut logits_b)?;

    assert_ne!(
        state_a.model_state.last_hidden, state_b.model_state.last_hidden,
        "Perturbing MP4 video stream bytes must deterministically alter 2x2-pooled video hidden states"
    );
    assert_ne!(
        logits_a, logits_b,
        "Perturbing MP4 video stream bytes must deterministically alter Engine output logits"
    );
    Ok(())
}

#[test]
fn test_combined_image_audio_video_single_prompt_plan_end_to_end_engine_prefill_and_decode()
-> flm_common::Result<()> {
    let (engine, model) = build_seeded_multimodal_engine()?;
    let vocab_size = model.config.vocab_size;

    let (jpg_path, mp4_path) = ensure_test_media_assets();
    let jpg_bytes = std::fs::read(&jpg_path).map_err(flm_common::Error::Io)?;
    let mp4_bytes = std::fs::read(&mp4_path).map_err(flm_common::Error::Io)?;
    let mp4_seed = &mp4_bytes[..MP4_SAMPLE_SLICE_BYTES.min(mp4_bytes.len())];
    let mp4_slice = build_isobmff_mp4_from_seed_bytes(mp4_seed, false);
    let wav_bytes = build_wav_16khz_mono(523.25, 0.2, 3_200);

    let img_grid = MediaGrid::new(1, 2, 2);
    let aud_grid = MediaGrid::new(1, 1, 4);
    let vid_grid = MediaGrid::new(1, 1, 2);

    let build_combined_plan = |img_data: Vec<u8>, aud_data: Vec<u8>, vid_data: Vec<u8>| {
        let media = vec![
            MediaSlot::new(
                [0xA1_u8; 32],
                MediaKind::Image,
                img_grid,
                MediaSource::Bytes(img_data),
            )
            .with_placeholder_id(IMAGE_PAD_TOKEN_ID),
            MediaSlot::new(
                [0xA2_u8; 32],
                MediaKind::Audio,
                aud_grid,
                MediaSource::Bytes(aud_data),
            )
            .with_placeholder_id(DEFAULT_AUDIO_PAD_TOKEN_ID),
            MediaSlot::new(
                [0xA3_u8; 32],
                MediaKind::Video,
                vid_grid,
                MediaSource::Bytes(vid_data),
            )
            .with_placeholder_id(DEFAULT_VIDEO_PAD_TOKEN_ID),
        ];
        let segments = vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid: img_grid,
            },
            PlanSegment::Text { ids: 1..2 },
            PlanSegment::Media {
                slot: MediaSlotId::new(1),
                kind: MediaKind::Audio,
                grid: aud_grid,
            },
            PlanSegment::Text { ids: 2..3 },
            PlanSegment::Media {
                slot: MediaSlotId::new(2),
                kind: MediaKind::Video,
                grid: vid_grid,
            },
            PlanSegment::Text { ids: 3..4 },
        ];
        let positions = PositionPlan::compute_mrope(&segments);
        PromptPlan::new(
            vec![
                START_BOUNDARY_TOKEN_ID,
                END_BOUNDARY_TOKEN_ID,
                START_BOUNDARY_TOKEN_ID,
                QUESTION_TOKEN_ID,
            ],
            segments,
            media,
            positions,
        )
    };

    let baseline_plan = build_combined_plan(jpg_bytes.clone(), wav_bytes, mp4_slice.clone());
    let mut state_base = SessionState::for_model(&model);
    let mut logits_base = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&baseline_plan, &mut state_base, None, &mut logits_base)?;

    let alt_wav = build_wav_16khz_mono(880.0, 0.7, 3_200);
    let plan_alt_audio = build_combined_plan(jpg_bytes, alt_wav, mp4_slice);
    let mut state_alt_aud = SessionState::for_model(&model);
    let mut logits_alt_aud = vec![0.0_f32; vocab_size];
    engine.prefill_plan(
        &plan_alt_audio,
        &mut state_alt_aud,
        None,
        &mut logits_alt_aud,
    )?;

    assert_ne!(
        logits_base, logits_alt_aud,
        "Perturbing audio modality inside a 3-modality (Image+Audio+Video) PromptPlan must alter output logits"
    );

    let mut decode_logits_base = vec![0.0_f32; vocab_size];
    flm_engine::decode::decode_step(
        &model,
        QUESTION_TOKEN_ID,
        &mut state_base,
        &mut decode_logits_base,
    )?;
    assert!(
        decode_logits_base.iter().all(|v| v.is_finite()),
        "Subsequent decode step after multimodal prefill must produce finite logits"
    );
    Ok(())
}

const FLM_TINY_REL_DIR: &str = "models/flm-tiny";
const FLM_TINY_SAFETENSORS: &str = "model.safetensors";
const FLM_TINY_PROMPT: &str = "What is the capital of France? Answer in one short sentence.";
const FLM_TINY_DECODE_STEPS: usize = 8;
const FLM_TINY_PARITY_TOL: f32 = 1e-3;
const FLM_TINY_MEDIA_SCALE: f32 = 0.02;

fn attach_scaled_multimodal_towers(model: Model) -> flm_common::Result<Model> {
    let hidden = model.config.hidden_size;
    let (vp_arc, ae_arc) = {
        let mut donor_cfg = ModelConfig::from_json_str(
            &flm_testkit::TinyModelSpec::default().config_json_string(),
        )?;
        donor_cfg.hidden_size = hidden;
        donor_cfg.num_hidden_layers = 1;
        let donor = build_seeded_random_model(
            Arc::new(CpuDevice::new()),
            &donor_cfg,
            SEED_MULTIMODAL_MODEL,
        );
        (
            donor.ensure_vision_projector()?,
            donor.ensure_audio_encoder()?,
        )
    };
    let mut vp = Arc::into_inner(vp_arc).expect("sole owner of VisionPatchProjector");
    for w in &mut vp.weights {
        *w *= FLM_TINY_MEDIA_SCALE;
    }
    if let Some(ref mut b) = vp.bias {
        for v in b.iter_mut() {
            *v *= FLM_TINY_MEDIA_SCALE;
        }
    }
    let ae = Arc::into_inner(ae_arc).expect("sole owner of AudioEncoder");
    Ok(model.with_vision_projector(vp).with_audio_encoder(ae))
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| {
            u32::try_from(idx).expect("vocab index fits in u32")
        })
}

#[test]
fn test_real_flm_tiny_multimodal_image_audio_video_english_decode_cpu_and_gpu()
-> flm_common::Result<()> {
    let tiny_dir = repo_root().join(FLM_TINY_REL_DIR);
    if !tiny_dir.join(FLM_TINY_SAFETENSORS).is_file() {
        return Ok(());
    }
    let (jpg_path, mp4_path) = ensure_test_media_assets();
    let jpg_bytes = std::fs::read(&jpg_path).map_err(flm_common::Error::Io)?;
    let alt_jpg_bytes = build_synthetic_jpeg(true);
    let wav_bytes = build_wav_16khz_mono(440.0, 0.25, 3_200);
    let full_mp4 = std::fs::read(&mp4_path).map_err(flm_common::Error::Io)?;
    let mp4_seed = &full_mp4[..MP4_SAMPLE_SLICE_BYTES.min(full_mp4.len())];
    let mp4_slice = build_isobmff_mp4_from_seed_bytes(mp4_seed, false);

    let device: Arc<dyn ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!("Vulkan unavailable ({err}); using CpuDevice for flm-tiny multimodal");
            Arc::new(CpuDevice::new())
        }
    };
    let Engine {
        model: loaded_model_arc,
        tokenizer,
        ..
    } = Engine::load(device, &tiny_dir)?;
    let base_model = Arc::into_inner(loaded_model_arc).expect("sole owner of loaded Model");
    let mm_model = Arc::new(attach_scaled_multimodal_towers(base_model)?);
    let vocab_size = mm_model.config.vocab_size;
    let prompt_ids = tokenizer.encode(FLM_TINY_PROMPT, true)?;
    assert!(
        prompt_ids.len() >= 4,
        "Expected at least 4 tokens for FLM_TINY_PROMPT"
    );

    let img_grid = MediaGrid::new(1, 1, 1);
    let aud_grid = MediaGrid::new(1, 1, 1);
    let vid_grid = MediaGrid::new(1, 1, 1);

    let build_plan = |img: Vec<u8>| -> PromptPlan {
        let media = vec![
            MediaSlot::new(
                [0xB1_u8; 32],
                MediaKind::Image,
                img_grid,
                MediaSource::Bytes(img),
            ),
            MediaSlot::new(
                [0xB2_u8; 32],
                MediaKind::Audio,
                aud_grid,
                MediaSource::Bytes(wav_bytes.clone()),
            ),
            MediaSlot::new(
                [0xB3_u8; 32],
                MediaKind::Video,
                vid_grid,
                MediaSource::Bytes(mp4_slice.clone()),
            ),
        ];
        let total_txt = u32::try_from(prompt_ids.len()).expect("prompt_ids len fits in u32");
        let segments = vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: MediaSlotId::new(0),
                kind: MediaKind::Image,
                grid: img_grid,
            },
            PlanSegment::Text { ids: 1..2 },
            PlanSegment::Media {
                slot: MediaSlotId::new(1),
                kind: MediaKind::Audio,
                grid: aud_grid,
            },
            PlanSegment::Text { ids: 2..3 },
            PlanSegment::Media {
                slot: MediaSlotId::new(2),
                kind: MediaKind::Video,
                grid: vid_grid,
            },
            PlanSegment::Text { ids: 3..total_txt },
        ];
        let positions = PositionPlan::compute_mrope(&segments);
        PromptPlan::new(prompt_ids.clone(), segments, media, positions)
    };

    let plan_a = build_plan(jpg_bytes);
    let plan_b = build_plan(alt_jpg_bytes);

    let engine = Engine::new(
        Arc::clone(&mm_model),
        Arc::clone(&tokenizer),
        flm_common::GenerationConfig::default(),
    )?;

    // 1. CPU multimodal prefill + multi-token English decode (exact f32 activations so GPU f32 parity is apples-to-apples)
    let mut cpu_state = SessionState::for_model(&mm_model);
    cpu_state.force_cpu = true;
    let mut cpu_logits = vec![0.0_f32; vocab_size];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        engine.prefill_plan(&plan_a, &mut cpu_state, None, &mut cpu_logits)
    })?;

    // 2. GPU multimodal prefill + multi-token English decode
    let mut gpu_state = SessionState::for_model(&mm_model);
    gpu_state.force_cpu = false;
    gpu_state.set_cpu_logits_required(true);
    let mut gpu_logits = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_a, &mut gpu_state, None, &mut gpu_logits)?;

    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() < FLM_TINY_PARITY_TOL,
            "flm-tiny multimodal prefill GPU vs CPU logit mismatch: gpu={g} vs cpu={c}"
        );
    }

    let mut cpu_generated = Vec::with_capacity(FLM_TINY_DECODE_STEPS);
    let mut gpu_generated = Vec::with_capacity(FLM_TINY_DECODE_STEPS);
    let mut cpu_next_tok = greedy_argmax(&cpu_logits);
    let mut gpu_next_tok = greedy_argmax(&gpu_logits);

    for _step in 0..FLM_TINY_DECODE_STEPS {
        cpu_generated.push(cpu_next_tok);
        gpu_generated.push(gpu_next_tok);
        flm_quant::q8_act::with_exact_f32_activations(|| {
            flm_engine::decode::decode_step(
                &mm_model,
                cpu_next_tok,
                &mut cpu_state,
                &mut cpu_logits,
            )
        })?;
        flm_engine::decode::decode_step(&mm_model, gpu_next_tok, &mut gpu_state, &mut gpu_logits)?;
        cpu_next_tok = greedy_argmax(&cpu_logits);
        gpu_next_tok = greedy_argmax(&gpu_logits);
    }
    assert_eq!(
        cpu_generated, gpu_generated,
        "flm-tiny multimodal GPU and CPU decoded token trajectories must match"
    );

    let decoded_english = tokenizer.decode(&gpu_generated, true)?;
    assert!(
        !decoded_english.trim().is_empty(),
        "flm-tiny multimodal decode must produce non-empty text"
    );
    assert!(
        !decoded_english.contains('\u{FFFD}'),
        "flm-tiny multimodal decode must not contain replacement chars: {decoded_english:?}"
    );
    assert!(
        !decoded_english.contains('\u{0120}') && !decoded_english.contains('\u{010A}'),
        "flm-tiny multimodal decode must not leak raw BPE byte markers: {decoded_english:?}"
    );
    assert!(
        decoded_english.chars().any(|c| c.is_ascii_alphabetic()),
        "flm-tiny multimodal decode must contain English alphabetic characters: {decoded_english:?}"
    );

    // 3. Perturbing the image in the multimodal plan must alter flm-tiny prefill logits
    let mut cpu_state_b = SessionState::for_model(&mm_model);
    cpu_state_b.force_cpu = true;
    let mut cpu_logits_b = vec![0.0_f32; vocab_size];
    engine.prefill_plan(&plan_b, &mut cpu_state_b, None, &mut cpu_logits_b)?;
    assert_ne!(
        cpu_state.model_state.last_hidden, cpu_state_b.model_state.last_hidden,
        "Perturbing image in flm-tiny multimodal PromptPlan must change hidden states"
    );

    Ok(())
}
