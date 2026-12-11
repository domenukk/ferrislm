// verification-level: V5
//! Integration tests for typed `ProcessorConfig` across 8 media processor families.
#![cfg(test)]

use std::num::NonZeroU8;

use flm_common::Error;
use flm_tokenizer::processor::{MediaProcessorKind, ProcessorConfig, ResampleFilter};

#[test]
fn test_qwen2_vl_preprocessor_config() {
    let json = r#"{
        "image_processor_type": "Qwen2VLImageProcessor",
        "min_pixels": 3136,
        "max_pixels": 1003520,
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.2613026, 0.2757771],
        "resample": 3
    }"#;
    let cfg = match ProcessorConfig::from_preprocessor_json(json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Qwen2VL config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::Qwen2Vl);
    assert!(cfg.supports_vision());
    assert!(!cfg.supports_audio());
    let Some(img) = cfg.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(
        img.patch_size,
        match NonZeroU8::new(14) {
            Some(v) => v,
            None => panic!("non-zero"),
        }
    );
    assert_eq!(
        img.spatial_merge_size,
        match NonZeroU8::new(2) {
            Some(v) => v,
            None => panic!("non-zero"),
        }
    );
    assert_eq!(img.resample, ResampleFilter::Bicubic);
    assert_eq!(img.min_pixels, Some(3136));
    assert_eq!(img.max_pixels, Some(1_003_520));
}

#[test]
fn test_qwen25_vl_refinement_from_window_size() {
    let preproc =
        r#"{"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14, "merge_size": 2}"#;
    let config_json = r#"{"vision_config": {"window_size": 112, "patch_size": 14}}"#;

    let preproc_val: serde_json::Value = match serde_json::from_str(preproc) {
        Ok(v) => v,
        Err(err) => panic!("{err:?}"),
    };
    let model_val: serde_json::Value = match serde_json::from_str(config_json) {
        Ok(v) => v,
        Err(err) => panic!("{err:?}"),
    };

    let cfg = match ProcessorConfig::from_json_parts(Some(&preproc_val), None, Some(&model_val)) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Qwen2.5VL config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::Qwen25Vl);
    let Some(img) = cfg.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(img.window_size, Some(112));
}

#[test]
fn test_gemma3_processor_config() {
    let json = r#"{
        "image_processor_type": "Gemma3ImageProcessor",
        "crop_size": 896,
        "image_seq_length": 256,
        "patch_size": 14,
        "do_pan_and_scan": true,
        "resample": "bilinear"
    }"#;
    let cfg = match ProcessorConfig::from_preprocessor_json(json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Gemma3 config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::Gemma3);
    assert!(cfg.supports_vision());
    let Some(img) = cfg.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(img.crop_size, Some(896));
    assert_eq!(img.tokens_per_crop, Some(256));
    assert!(img.do_pan_and_scan);
    assert_eq!(img.resample, ResampleFilter::Bilinear);
}

#[test]
fn test_llava_and_llava_next_processor_config() {
    let llava_json = r#"{
        "image_processor_type": "LlavaImageProcessor",
        "image_size": 336,
        "patch_size": 14
    }"#;
    let cfg_llava = match ProcessorConfig::from_preprocessor_json(llava_json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Llava config: {err:?}"),
    };
    assert_eq!(cfg_llava.kind, MediaProcessorKind::Llava);
    let Some(img_llava) = cfg_llava.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(img_llava.image_size, Some(336));

    let llava_next_json = r#"{
        "image_processor_type": "LlavaNextImageProcessor",
        "image_size": 336,
        "patch_size": 14
    }"#;
    let cfg_next = match ProcessorConfig::from_preprocessor_json(llava_next_json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse LlavaNext config: {err:?}"),
    };
    assert_eq!(cfg_next.kind, MediaProcessorKind::LlavaNext);
}

#[test]
fn test_pixtral_processor_config() {
    let json = r#"{
        "image_processor_type": "PixtralImageProcessor",
        "longest_edge": 1024,
        "patch_size": 16
    }"#;
    let cfg = match ProcessorConfig::from_preprocessor_json(json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Pixtral config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::Pixtral);
    let Some(img) = cfg.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(img.longest_edge, Some(1024));
    assert_eq!(
        img.patch_size,
        match NonZeroU8::new(16) {
            Some(v) => v,
            None => panic!("non-zero"),
        }
    );
}

#[test]
fn test_idefics3_processor_config() {
    let json = r#"{
        "image_processor_type": "Idefics3ImageProcessor",
        "image_size": 364,
        "patch_size": 14
    }"#;
    let cfg = match ProcessorConfig::from_preprocessor_json(json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Idefics3 config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::Idefics3);
    let Some(img) = cfg.image.as_ref() else {
        panic!("expected image processor config");
    };
    assert_eq!(img.image_size, Some(364));
}

#[test]
fn test_whisper_audio_processor_config() {
    let json = r#"{
        "feature_extractor_type": "WhisperFeatureExtractor",
        "sampling_rate": 16000,
        "feature_size": 128,
        "hop_length": 160,
        "n_fft": 400
    }"#;
    let cfg = match ProcessorConfig::from_preprocessor_json(json) {
        Ok(c) => c,
        Err(err) => panic!("failed to parse Whisper config: {err:?}"),
    };
    assert_eq!(cfg.kind, MediaProcessorKind::WhisperAudio);
    assert!(!cfg.supports_vision());
    assert!(cfg.supports_audio());
    let Some(aud) = cfg.audio.as_ref() else {
        panic!("expected audio processor config");
    };
    assert_eq!(aud.sampling_rate, 16000);
    assert_eq!(aud.num_mel_bins, 128);
    assert_eq!(aud.hop_length, 160);
    assert_eq!(aud.n_fft, 400);
}

#[test]
fn test_unknown_image_processor_fails_with_class_name() {
    let json = r#"{"image_processor_type": "FutureUnknownImageProcessor"}"#;
    match ProcessorConfig::from_preprocessor_json(json) {
        Ok(_) => panic!("expected error on unknown processor type"),
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains("FutureUnknownImageProcessor"),
                "error message must name the offending class: '{msg}'"
            );
        }
        Err(err) => panic!("unexpected error type: {err:?}"),
    }
}

#[test]
fn test_invalid_patch_size_zero_fails() {
    let json = r#"{"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 0}"#;
    match ProcessorConfig::from_preprocessor_json(json) {
        Ok(_) => panic!("expected error on patch_size = 0"),
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains("patch_size"),
                "error message must name offending field: '{msg}'"
            );
        }
        Err(err) => panic!("unexpected error type: {err:?}"),
    }
}

#[test]
fn test_invalid_resample_filter_fails() {
    let json =
        r#"{"image_processor_type": "Qwen2VLImageProcessor", "resample": "invalid_filter_name"}"#;
    match ProcessorConfig::from_preprocessor_json(json) {
        Ok(_) => panic!("expected error on invalid resample"),
        Err(Error::Config(msg)) => {
            assert!(
                msg.contains("resample"),
                "error message must mention resample: '{msg}'"
            );
        }
        Err(err) => panic!("unexpected error type: {err:?}"),
    }
}
