// verification-level: V5
//! Acceptance tests for `L145.C.1`: Projector registry (`ProjectorKind`) and generic vision towers (`VisionTowerSpec`).
//!
//! Verifies `docs/design/llama_cpp_parity_ecosystem.md` §5.1–§5.3:
//! 1. `ProjectorKind` maps all Hugging Face `vision_config.model_type`, `audio_config.model_type`,
//!    and GGUF `clip.projector_type` strings to canonical projector kinds, and rejects unknown
//!    strings with `Error::Config` (zero silent fallback).
//! 2. `VISION_PROJECTOR_KINDS_PRIORITY_ORDER` covers the ecosystem §5.3 priority tiers in order.
//! 3. `VisionTowerSpec` assembles generic towers from `PatchEmbeddingKind`, `VisionBlockKind`,
//!    and `VisionMergerKind` enums for every supported VLM family and emits the documented
//!    post-merger token count (`n_patches / merge_factor^2` or `num_queries`).
//! 4. Gate R: skipping the merger stage (`forward_encoder_only_cpu`) yields the unmerged patch
//!    count, which differs from the documented post-merger token count.
#![cfg(test)]

use flm_common::Error;
use flm_model::vision::{
    AUDIO_PROJECTOR_KINDS, DEFAULT_RESAMPLER_NUM_QUERIES, PatchEmbeddingKind, ProjectorKind,
    VISION_PROJECTOR_KINDS_PRIORITY_ORDER, VisionActFn, VisionBlockKind, VisionConfig,
    VisionMergerKind, VisionTowerSpec,
};
use flm_ops::kernels::pixel_unshuffle::PixelUnshuffleReduce;

fn tiny_vision_config(out_hidden_size: usize) -> VisionConfig {
    VisionConfig {
        patch_size: 7,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        in_channels: 3,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        head_dim: 4,
        window_size: None,
        act_fn: VisionActFn::GeluErf,
        merger_reduce: PixelUnshuffleReduce::None,
        out_hidden_size,
    }
}

#[test]
fn test_projector_kind_hf_and_gguf_resolution_and_unknown_rejection() {
    let hf_vision_cases = [
        ("qwen2_vl", ProjectorKind::Qwen2Vl),
        ("qwen2_5_vl", ProjectorKind::Qwen2_5Vl),
        ("qwen2_5_omni_vision", ProjectorKind::Qwen2_5Vl),
        ("qwen3_vl", ProjectorKind::Qwen3Vl),
        ("qwen3_5", ProjectorKind::Qwen3Vl),
        ("qwen3_5_moe", ProjectorKind::Qwen3Vl),
        ("siglip", ProjectorKind::Siglip),
        ("siglip_vision_model", ProjectorKind::Siglip),
        ("paligemma", ProjectorKind::Siglip),
        ("gemma3", ProjectorKind::Gemma3),
        ("gemma3_vision", ProjectorKind::Gemma3),
        ("gemma4", ProjectorKind::Gemma4v),
        ("gemma4v", ProjectorKind::Gemma4v),
        ("pixtral", ProjectorKind::Pixtral),
        ("ministral3", ProjectorKind::Pixtral),
        ("llama4_vision_model", ProjectorKind::Llama4Vision),
        ("mllama", ProjectorKind::Llama4Vision),
        ("intern_vit_6b", ProjectorKind::InternVit),
        ("internvl", ProjectorKind::InternVit),
        ("minicpmv", ProjectorKind::MiniCpmV),
        ("moonvit", ProjectorKind::MoonVit),
        ("kimi_vl", ProjectorKind::MoonVit),
        ("glm4v", ProjectorKind::Glm4v),
        ("phi4mm", ProjectorKind::Phi4Multimodal),
        ("phi3_v", ProjectorKind::Phi4Multimodal),
        ("lfm2_vl", ProjectorKind::Lfm2Vl),
        ("clip_vision_model", ProjectorKind::LlavaClip),
        ("llava", ProjectorKind::LlavaClip),
        ("idefics3", ProjectorKind::SmolVlm),
        ("smolvlm", ProjectorKind::SmolVlm),
        ("deepseek_vl_v2", ProjectorKind::DeepseekOcr),
        ("got_ocr2", ProjectorKind::DeepseekOcr),
        ("lighton_ocr", ProjectorKind::DeepseekOcr),
        ("paddle_ocr_vl", ProjectorKind::DeepseekOcr),
    ];

    for (raw, expected) in hf_vision_cases {
        let resolved = ProjectorKind::from_hf_vision_model_type(raw)
            .unwrap_or_else(|e| panic!("Failed to resolve HF vision model_type '{raw}': {e}"));
        assert_eq!(
            resolved, expected,
            "Mismatch for HF vision model_type '{raw}'"
        );
        assert!(resolved.is_vision());
        assert!(!resolved.is_audio());
    }

    let hf_audio_cases = [
        ("whisper", ProjectorKind::WhisperAudio),
        ("whisper_encoder", ProjectorKind::WhisperAudio),
        ("ultravox", ProjectorKind::UltravoxAudio),
        ("voxtral", ProjectorKind::VoxtralAudio),
        ("conformer", ProjectorKind::VoxtralAudio),
        ("qwen2_audio", ProjectorKind::Qwen2Audio),
    ];

    for (raw, expected) in hf_audio_cases {
        let resolved = ProjectorKind::from_hf_audio_model_type(raw)
            .unwrap_or_else(|e| panic!("Failed to resolve HF audio model_type '{raw}': {e}"));
        assert_eq!(
            resolved, expected,
            "Mismatch for HF audio model_type '{raw}'"
        );
        assert!(resolved.is_audio());
        assert!(!resolved.is_vision());
    }

    for &kind in VISION_PROJECTOR_KINDS_PRIORITY_ORDER
        .iter()
        .chain(AUDIO_PROJECTOR_KINDS.iter())
    {
        let gguf_str = kind.gguf_projector_type();
        let roundtripped = ProjectorKind::from_gguf_projector_type(gguf_str)
            .unwrap_or_else(|e| panic!("Failed to roundtrip GGUF type '{gguf_str}': {e}"));
        assert_eq!(roundtripped, kind);
    }

    // Unknown strings must return Error::Config (never fallback)
    for bad in ["", "unknown_vit", "gpt2", "bert"] {
        let err_v = ProjectorKind::from_hf_vision_model_type(bad)
            .expect_err("Unknown HF vision model_type must fail");
        assert!(
            matches!(err_v, Error::Config(_)),
            "Expected Error::Config, got {err_v:?}"
        );

        let err_a = ProjectorKind::from_hf_audio_model_type(bad)
            .expect_err("Unknown HF audio model_type must fail");
        assert!(
            matches!(err_a, Error::Config(_)),
            "Expected Error::Config, got {err_a:?}"
        );

        let err_g = ProjectorKind::from_gguf_projector_type(bad)
            .expect_err("Unknown GGUF clip.projector_type must fail");
        assert!(
            matches!(err_g, Error::Config(_)),
            "Expected Error::Config, got {err_g:?}"
        );
    }
}

#[test]
fn test_priority_order_and_config_json_parsing() {
    let kinds = ProjectorKind::all_vision_kinds_in_priority_order();
    assert_eq!(kinds.len(), 17);

    let mut prev_tier = 1u8;
    for &kind in kinds {
        let tier = kind.priority_tier();
        assert!(
            (1..=9).contains(&tier),
            "Vision projector {kind:?} must have priority tier in 1..=9, got {tier}"
        );
        assert!(
            tier >= prev_tier,
            "VISION_PROJECTOR_KINDS_PRIORITY_ORDER must be sorted by priority tier: {kind:?} (tier {tier}) < {prev_tier}"
        );
        prev_tier = tier;
    }

    // Valid config.json with explicit vision_config.model_type
    let qwen25_cfg = serde_json::json!({
        "model_type": "qwen2_5_vl",
        "hidden_size": 32,
        "vision_config": {
            "model_type": "qwen2_5_vl",
            "image_size": 28,
            "patch_size": 7,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "spatial_merge_size": 2
        }
    });
    let spec = VisionTowerSpec::from_config_json(&qwen25_cfg)
        .expect("Valid Qwen2.5-VL config.json must build VisionTowerSpec");
    assert_eq!(spec.kind, ProjectorKind::Qwen2_5Vl);
    assert_eq!(spec.config.out_hidden_size, 32);
    assert_eq!(
        spec.patch_embedding,
        PatchEmbeddingKind::Conv3d {
            patch_size: 7,
            temporal_patch_size: 2,
            in_channels: 3
        }
    );
    assert!(matches!(
        spec.block_kind,
        VisionBlockKind::WindowedRope2dVit { .. }
    ));
    assert_eq!(spec.merger_kind, VisionMergerKind::SpatialMerge2x2);

    // Invalid config.json with unknown vision_config.model_type must error
    let bad_cfg = serde_json::json!({
        "vision_config": {
            "model_type": "nonexistent_projector_xyz"
        }
    });
    let err = VisionTowerSpec::from_config_json(&bad_cfg)
        .expect_err("Unknown vision_config.model_type must fail");
    assert!(matches!(err, Error::Config(_)));
}

#[test]
fn test_all_priority_vision_towers_forward_and_gate_r_merger_token_counts() {
    let grid_h = 4usize;
    let grid_w = 4usize;
    let num_patches = grid_h * grid_w; // 16 patches
    let out_hidden_size = 24usize;

    for (idx, &kind) in ProjectorKind::all_vision_kinds_in_priority_order()
        .iter()
        .enumerate()
    {
        let cfg = tiny_vision_config(out_hidden_size);
        let spec = VisionTowerSpec::from_kind_and_config(kind, cfg)
            .unwrap_or_else(|e| panic!("Failed to create VisionTowerSpec for {kind:?}: {e}"));

        let patch_dim = spec.patch_embedding.patch_dim();
        let patches: Vec<f32> = (0..(num_patches * patch_dim))
            .map(|i| {
                let rem = match u8::try_from((i + idx * 17) % 31).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(rem) - 15.0_f32) * 0.02_f32
            })
            .collect();

        let tower = spec
            .build_deterministic_tower(
                42 + (match u64::try_from(idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }),
            )
            .unwrap_or_else(|e| panic!("Failed to build deterministic tower for {kind:?}: {e}"));

        // Full tower execution (including merger)
        let merged_out = tower
            .forward_cpu(&patches, grid_h, grid_w)
            .unwrap_or_else(|e| panic!("forward_cpu failed for {kind:?}: {e}"));

        let expected_tokens = match spec.merger_kind {
            VisionMergerKind::SpatialMerge2x2 => num_patches.div_euclid(4),
            VisionMergerKind::PixelShuffle { scale_factor } => {
                num_patches.div_euclid(scale_factor * scale_factor)
            }
            VisionMergerKind::AvgPool2d { kernel_size } => {
                num_patches.div_euclid(kernel_size * kernel_size)
            }
            VisionMergerKind::PerceiverResampler { num_queries }
            | VisionMergerKind::QFormer { num_queries } => {
                assert_eq!(num_queries, DEFAULT_RESAMPLER_NUM_QUERIES);
                num_queries
            }
            VisionMergerKind::Mlp2xGelu | VisionMergerKind::Linear => num_patches,
        };

        assert_eq!(
            spec.expected_token_count(grid_h, grid_w)
                .expect("expected_token_count"),
            expected_tokens
        );

        let actual_tokens = merged_out.len().div_euclid(out_hidden_size);
        assert_eq!(
            actual_tokens, expected_tokens,
            "Tower {kind:?} emitted {actual_tokens} tokens, expected documented token count {expected_tokens}"
        );
        assert!(
            merged_out.iter().all(|v| v.is_finite()),
            "Tower {kind:?} produced non-finite output values"
        );
        assert!(
            merged_out.iter().any(|&v| v.abs() > 1e-6),
            "Tower {kind:?} produced all-zero output values"
        );

        // Gate R verification: skipping the merger stage (`forward_encoder_only_cpu`) leaves
        // `unmerged_tokens == num_patches` (16), which differs from `expected_tokens` (4 or 64)
        // for every spatial-reducing / resampler tower!
        let encoder_only_out = tower
            .forward_encoder_only_cpu(&patches, grid_h, grid_w)
            .expect("forward_encoder_only_cpu");
        let unmerged_tokens = encoder_only_out.len().div_euclid(spec.config.hidden_size);
        assert_eq!(unmerged_tokens, num_patches);

        if !matches!(
            spec.merger_kind,
            VisionMergerKind::Mlp2xGelu | VisionMergerKind::Linear
        ) {
            assert_ne!(
                unmerged_tokens, expected_tokens,
                "Gate R: skipping the merger stage on {kind:?} must yield a different token count ({unmerged_tokens} vs {expected_tokens})"
            );
        }
    }
}
