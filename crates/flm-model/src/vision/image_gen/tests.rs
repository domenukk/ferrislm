//! Unit tests for `vision::image_gen` (`MotFlowMatchingImageGenerator`, rectified-flow ODE
//! solvers, exponential time shift, and `VqImageTokenDecoder`).

#![cfg(test)]

use super::*;

#[test]
fn test_exponential_time_shift_bounds_monotonicity_and_resolution_scaling() {
    let ts = TimeShiftConfig::default();
    assert!((ts.compute_mu(DEFAULT_BASE_IMAGE_SEQ_LEN) - DEFAULT_TIME_SHIFT_BASE).abs() < 1e-6);
    assert!((ts.compute_mu(DEFAULT_MAX_IMAGE_SEQ_LEN) - DEFAULT_TIME_SHIFT_MAX).abs() < 1e-6);
    assert!(ts.shift_timestep(0.5, 4096) > ts.shift_timestep(0.5, 256));

    let sched = ts.build_schedule(8, 1024).expect("build shifted schedule");
    assert_eq!(sched.len(), 9);
    assert!((sched[0] - 1.0).abs() < 1e-6);
    assert!(sched[8].abs() < 1e-6);
    for pair in sched.windows(2) {
        assert!(
            pair[0] > pair[1],
            "schedule must strictly descend: {} <= {}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn test_rectified_flow_euler_and_heun_solve_linear_velocity_ode() {
    // dx/dt = x (from t=1 to t=0 -> x(0) = x(1) * e^{-1})
    let schedule: Vec<f32> = (0..=20u16).map(|i| 1.0 - (f32::from(i) / 20.0)).collect();
    let exact = (-1.0_f32).exp();

    let mut x_euler = vec![1.0_f32];
    rectified_flow_integrate(&mut x_euler, &schedule, OdeSolverKind::Euler, |x, _t| {
        Ok(x.to_vec())
    })
    .expect("euler integrate");

    let mut x_heun = vec![1.0_f32];
    rectified_flow_integrate(&mut x_heun, &schedule, OdeSolverKind::Heun, |x, _t| {
        Ok(x.to_vec())
    })
    .expect("heun integrate");

    let euler_err = (x_euler[0] - exact).abs();
    let heun_err = (x_heun[0] - exact).abs();
    assert!(euler_err < 0.02, "euler err too large: {euler_err}");
    assert!(
        heun_err < euler_err * 0.1,
        "2nd-order Heun ({heun_err}) must be dramatically more accurate than Euler ({euler_err})"
    );
}

#[test]
fn test_mot_flow_matching_generator_emits_valid_png_and_supports_edits() {
    let generator = MotFlowMatchingImageGenerator::from_deterministic_seed(
        MotFlowMatchingConfig::test_fixture(),
        99,
    )
    .expect("build MoT generator");

    let out_a = generator
        .generate_image(&ImageGenRequest {
            prompt: "a glowing alpine lake at sunrise".to_owned(),
            width: 32,
            height: 32,
            steps: Some(4),
            guidance_scale: Some(3.5),
            seed: Some(1234),
        })
        .expect("generate image A");
    assert_eq!((out_a.width, out_a.height), (32, 32));
    assert!(out_a.png_bytes.starts_with(&[0x89, b'P', b'N', b'G']));
    let dec_a = image::load_from_memory(&out_a.png_bytes)
        .expect("decode PNG A")
        .to_rgb8();
    assert_eq!((dec_a.width(), dec_a.height()), (32, 32));

    // Gate R: distinct prompt with same seed must yield distinct pixels!
    let out_b = generator
        .generate_image(&ImageGenRequest {
            prompt: "dark volcanic obsidian canyon at midnight".to_owned(),
            width: 32,
            height: 32,
            steps: Some(4),
            guidance_scale: Some(3.5),
            seed: Some(1234),
        })
        .expect("generate image B");
    let dec_b = image::load_from_memory(&out_b.png_bytes)
        .expect("decode PNG B")
        .to_rgb8();
    assert_ne!(
        dec_a.as_raw(),
        dec_b.as_raw(),
        "Gate R: distinct prompts must condition distinct generated RGB pixels"
    );

    // Edit real PNG bytes from out_a
    let edited = generator
        .edit_image(&ImageEditRequest {
            prompt: "add dramatic golden aurora in the sky".to_owned(),
            image_bytes: out_a.png_bytes,
            width: 32,
            height: 32,
            strength: Some(0.5),
            steps: Some(4),
            guidance_scale: Some(3.0),
            seed: Some(4321),
        })
        .expect("edit image");
    let dec_edit = image::load_from_memory(&edited.png_bytes)
        .expect("decode edited PNG")
        .to_rgb8();
    assert_eq!((dec_edit.width(), dec_edit.height()), (32, 32));
    assert_ne!(dec_edit.as_raw(), dec_a.as_raw());
}

#[test]
fn test_vq_image_token_decoder_parses_tags_and_decodes_png() {
    let tokens = [
        3u32, 17, 42, 108, 7, 19, 64, 91, 11, 22, 33, 44, 55, 66, 77, 88,
    ];
    let formatted = format!(
        "Here is your image: {}",
        format_discrete_image_tokens(&tokens)
    );
    let parsed = parse_discrete_image_tokens(&formatted).expect("parse image tokens");
    assert_eq!(parsed, tokens);
    assert_eq!(
        strip_discrete_image_token_spans(&formatted),
        "Here is your image:"
    );

    let decoder =
        VqImageTokenDecoder::from_deterministic_seed(VqImageDecoderConfig::test_fixture(), 55)
            .expect("build VQ decoder");
    let img = decoder
        .decode_tokens_to_png(&parsed, None, None)
        .expect("decode VQ tokens");
    assert_eq!((img.width, img.height), (32, 32));
    let decoded_rgb = image::load_from_memory(&img.png_bytes)
        .expect("decode VQ PNG")
        .to_rgb8();
    assert_eq!((decoded_rgb.width(), decoded_rgb.height()), (32, 32));
}

fn build_png_ihdr_bomb(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::from([0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8u8, 2, 0, 0, 0]);
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in &ihdr {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc ^= 0xFFFF_FFFF;
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&crc.to_be_bytes());
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IEND");
    png.extend_from_slice(&0xAE42_6082u32.to_be_bytes());
    png
}

#[test]
fn test_decode_rgb8_bounded_and_mot_edit_reject_high_dimension_png_bomb() {
    let bomb = build_png_ihdr_bomb(16_384, 16_384);
    let err = decode_rgb8_bounded(&bomb)
        .expect_err("16384x16384 PNG bomb must be rejected by decode_rgb8_bounded");
    assert!(
        err.to_string().contains("Bounded image decode"),
        "unexpected decode error: {err}"
    );

    let generator = MotFlowMatchingImageGenerator::from_deterministic_seed(
        MotFlowMatchingConfig::test_fixture(),
        19,
    )
    .expect("build MoT generator");
    let edit_err = generator
        .edit_image(&ImageEditRequest {
            prompt: "recolor".to_owned(),
            image_bytes: bomb,
            width: 32,
            height: 32,
            strength: Some(0.5),
            steps: Some(2),
            guidance_scale: Some(2.0),
            seed: Some(7),
        })
        .expect_err("edit_image must reject high-dimension PNG bomb");
    assert!(
        edit_err.to_string().contains("Bounded image decode"),
        "unexpected edit error: {edit_err}"
    );
}

#[test]
fn test_mot_and_vq_safetensors_roundtrip_and_loud_shape_missing_errors() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. MotFlowMatchingImageGenerator on-disk SafeTensors roundtrip
    let mot_cfg = MotFlowMatchingConfig::test_fixture();
    let orig_mot =
        MotFlowMatchingImageGenerator::from_deterministic_seed(mot_cfg.clone(), 123).expect("mot");
    let mot_dir = tmp.path().join("mot_ckpt");
    std::fs::create_dir_all(&mot_dir).expect("mkdir mot");
    orig_mot
        .save_safetensors(mot_dir.join("model.safetensors"))
        .expect("save mot safetensors");
    let loaded_mot = MotFlowMatchingImageGenerator::from_safetensors_dir(&mot_dir, mot_cfg.clone())
        .expect("load mot from safetensors dir");
    let req = ImageGenRequest {
        prompt: "mountain sunrise".to_owned(),
        width: 32,
        height: 32,
        steps: Some(4),
        guidance_scale: Some(3.0),
        seed: Some(77),
    };
    assert_eq!(
        orig_mot.generate_image(&req).expect("orig mot gen"),
        loaded_mot.generate_image(&req).expect("loaded mot gen")
    );

    let mut wrong_mot_cfg = mot_cfg;
    wrong_mot_cfg.hidden_size = 64;
    let mot_shape_err =
        MotFlowMatchingImageGenerator::from_safetensors_dir(&mot_dir, wrong_mot_cfg)
            .expect_err("mismatched MoT hidden_size must fail loudly");
    assert!(mot_shape_err.to_string().contains("shape"));

    // 2. VqImageTokenDecoder on-disk SafeTensors roundtrip
    let vq_cfg = VqImageDecoderConfig::test_fixture();
    let orig_vq = VqImageTokenDecoder::from_deterministic_seed(vq_cfg, 456).expect("vq");
    let vq_dir = tmp.path().join("vq_ckpt");
    std::fs::create_dir_all(&vq_dir).expect("mkdir vq");
    orig_vq
        .save_safetensors(vq_dir.join("model.safetensors"))
        .expect("save vq safetensors");
    let loaded_vq = VqImageTokenDecoder::from_safetensors_dir(&vq_dir, vq_cfg)
        .expect("load vq from safetensors dir");
    let tokens = [1u32, 9, 17, 25];
    assert_eq!(
        orig_vq
            .decode_tokens_to_png(&tokens, None, None)
            .expect("orig vq"),
        loaded_vq
            .decode_tokens_to_png(&tokens, None, None)
            .expect("loaded vq")
    );

    // Loading VQ checkpoint into MoT must fail loudly on missing tensor!
    let missing_err = MotFlowMatchingImageGenerator::from_safetensors_dir(
        &vq_dir,
        MotFlowMatchingConfig::test_fixture(),
    )
    .expect_err("loading VQ safetensors into MoT must fail loudly");
    assert!(missing_err.to_string().contains("missing"));

    // Shape mismatch on VQ must fail loudly!
    let mut wrong_vq_cfg = vq_cfg;
    wrong_vq_cfg.vocab_size = 512;
    let vq_shape_err = VqImageTokenDecoder::from_safetensors_dir(&vq_dir, wrong_vq_cfg)
        .expect_err("mismatched VQ vocab_size must fail loudly");
    assert!(vq_shape_err.to_string().contains("shape"));
}
