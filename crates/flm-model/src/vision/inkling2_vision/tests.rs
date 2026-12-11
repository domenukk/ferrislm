//! Unit tests for [`Inkling2VisionEncoder`]: config parsing, 2D posemb interpolation,
//! PNG encoding parity, bounded decompression bomb rejection, and `SafeTensors` checkpoint loading.

#![cfg(test)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Cursor},
};

use flm_common::{DType, Shape};
use flm_safetensors::{DeclaredTensor, SafeTensorsWriter};
use image::{ImageFormat, Rgb, RgbImage};

use super::*;

fn encode_solid_png(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for pixel in img.pixels_mut() {
        *pixel = Rgb(color);
    }
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png)
        .expect("encode solid png");
    out.into_inner()
}

/// Craft a minimal PNG signature + IHDR claiming `width x height` (e.g. `16384x16384`) with valid
/// CRC-32 so the image decoder immediately inspects dimensions and rejects without OOM.
fn build_png_ihdr_bomb(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::from([0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8u8, 2, 0, 0, 0]); // 8-bit RGB, deflate, filter 0, non-interlaced
    // IEEE 802.3 CRC-32 over chunk type + data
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
    // Minimal IEND chunk
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IEND");
    png.extend_from_slice(&0xAE42_6082u32.to_be_bytes());
    png
}

#[test]
fn test_inkling2_vision_config_parses_production_fields() {
    let raw = r#"{
        "model_type": "inkling2_loop",
        "vision_config": {
            "model_type": "inkling2_vision",
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "projection_hidden_dim": 4096,
            "text_hidden_size": 2304,
            "posemb_grid_size": 32,
            "temporal_patch_size": 2,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "hidden_act": "silu"
        }
    }"#;
    let cfg = Inkling2VisionConfig::from_config_json_str(raw).expect("parse inkling2 vision");
    assert_eq!(cfg.native_patch_size, INKLING2_NATIVE_PATCH_SIZE);
    assert_eq!(cfg.adapter_merge_size, INKLING2_ADAPTER_MERGE_SIZE);
    assert_eq!(cfg.hidden_size, INKLING2_VISION_HIDDEN_SIZE);
    assert_eq!(cfg.projection_hidden_dim, INKLING2_PROJECTION_HIDDEN_DIM);
    assert_eq!(cfg.text_hidden_size, INKLING2_TEXT_HIDDEN_SIZE);
    assert_eq!(cfg.posemb_grid_size, INKLING2_POSEMB_GRID_SIZE);
    assert_eq!(cfg.temporal_patch_size, INKLING2_TEMPORAL_PATCH_SIZE);
    assert_eq!(cfg.act_fn, VisionActFn::Silu);
}

#[test]
fn test_inkling2_2d_bilinear_posemb_interpolation_corners_and_midpoint() {
    let mut cfg = Inkling2VisionConfig::test_fixture();
    cfg.posemb_grid_size = 2;
    cfg.hidden_size = 4;
    cfg.num_attention_heads = 2;
    cfg.intermediate_size = 8;
    let mut enc = Inkling2VisionEncoder::from_deterministic_seed(cfg, 7).expect("build enc");
    enc.posemb = vec![
        0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0,
    ];
    let interp = enc.interpolate_posemb_2d(3, 3).expect("interp 3x3");
    assert!((interp[0] - 0.0).abs() < 1e-5);
    assert!((interp[4 * 4] - 3.0).abs() < 1e-5);
    assert!((interp[8 * 4] - 6.0).abs() < 1e-5);
}

#[test]
fn test_inkling2_vision_encoder_decodes_png_and_distinguishes_images() {
    let cfg = Inkling2VisionConfig::test_fixture();
    let encoder = Inkling2VisionEncoder::from_deterministic_seed(cfg.clone(), 42)
        .expect("build inkling2 vision encoder");
    let red_png = encode_solid_png(16, 16, [240, 20, 20]);
    let blue_png = encode_solid_png(16, 16, [20, 20, 240]);

    let red_out = encoder.encode_image_bytes(&red_png).expect("encode red");
    let blue_out = encoder.encode_image_bytes(&blue_png).expect("encode blue");

    assert_eq!(red_out.grid_h, 4);
    assert_eq!(red_out.grid_w, 4);
    assert_eq!(red_out.num_visual_tokens, 4);
    assert_eq!(
        red_out.embeddings.len(),
        red_out.num_visual_tokens * cfg.text_hidden_size
    );
    assert!(red_out.embeddings.iter().all(|v| v.is_finite()));
    assert!(red_out.embeddings.iter().any(|&v| v.abs() > 1e-6));

    let max_diff = red_out
        .embeddings
        .iter()
        .zip(blue_out.embeddings.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "Distinct images must produce distinct visual token embeddings (max_diff={max_diff})"
    );
}

#[test]
fn test_inkling2_vision_encoder_rejects_high_dimension_png_bomb_without_oom() {
    let encoder =
        Inkling2VisionEncoder::from_deterministic_seed(Inkling2VisionConfig::test_fixture(), 11)
            .expect("build encoder");
    let bomb = build_png_ihdr_bomb(16_384, 16_384);
    let err = encoder
        .encode_image_bytes(&bomb)
        .expect_err("16384x16384 PNG bomb must be rejected before pixel allocation");
    assert!(
        err.to_string().contains("Bounded image decode"),
        "unexpected error message: {err}"
    );
}

#[test]
fn test_inkling2_vision_encoder_safetensors_dir_roundtrip_and_loud_errors() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg = Inkling2VisionConfig::test_fixture();
    let original = Inkling2VisionEncoder::from_deterministic_seed(cfg.clone(), 73)
        .expect("build original encoder");

    let cfg_json = format!(
        r#"{{
            "model_type": "inkling2_loop",
            "vision_config": {{
                "native_patch_size": {},
                "adapter_merge_size": {},
                "hidden_size": {},
                "intermediate_size": {},
                "projection_hidden_dim": {},
                "text_hidden_size": {},
                "posemb_grid_size": {},
                "temporal_patch_size": {},
                "in_channels": {},
                "num_hidden_layers": {},
                "num_attention_heads": {},
                "hidden_act": "silu"
            }}
        }}"#,
        cfg.native_patch_size,
        cfg.adapter_merge_size,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.projection_hidden_dim,
        cfg.text_hidden_size,
        cfg.posemb_grid_size,
        cfg.temporal_patch_size,
        cfg.in_channels,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
    );
    std::fs::write(tmp.path().join("config.json"), cfg_json).expect("write config.json");
    original
        .save_safetensors(tmp.path().join("model.safetensors"))
        .expect("save inkling2 safetensors");

    let reloaded = Inkling2VisionEncoder::from_safetensors_dir(tmp.path())
        .expect("reload Inkling2VisionEncoder from safetensors dir");
    let png = encode_solid_png(16, 16, [180, 90, 45]);
    let orig_out = original.encode_image_bytes(&png).expect("orig encode");
    let reload_out = reloaded.encode_image_bytes(&png).expect("reload encode");
    assert_eq!(orig_out, reload_out);

    // Shape mismatch must fail loudly.
    let mut wrong_cfg = cfg;
    wrong_cfg.text_hidden_size = 32;
    let shape_err = Inkling2VisionEncoder::from_safetensors_dir_with_config(tmp.path(), wrong_cfg)
        .expect_err("shape mismatch must fail loudly");
    assert!(
        shape_err.to_string().contains("shape"),
        "expected shape mismatch error, got: {shape_err}"
    );

    // Missing tensor must fail loudly.
    let incomplete_path = tmp.path().join("incomplete.safetensors");
    let file = File::create(&incomplete_path).expect("create incomplete file");
    let decls = vec![
        DeclaredTensor::new("dummy.weight", DType::F32, Shape::new(&[4]).expect("shape"))
            .expect("decl"),
    ];
    let mut writer = SafeTensorsWriter::new(BufWriter::new(file), decls, BTreeMap::new())
        .expect("create writer");
    writer
        .write_tensor("dummy.weight", bytemuck::cast_slice(&[1.0_f32; 4]))
        .expect("write dummy");
    let (_w, _r) = writer.finish_into_inner().expect("finish incomplete");

    let missing_err = Inkling2VisionEncoder::from_safetensors_dir_with_config(
        &incomplete_path,
        Inkling2VisionConfig::test_fixture(),
    )
    .expect_err("missing tensor must fail loudly");
    assert!(
        missing_err.to_string().contains("missing"),
        "expected missing tensor error, got: {missing_err}"
    );
}
