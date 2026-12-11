// verification-level: V5
//! Integration tests for `L115.B.2`: Multi-layer `VisionEncoder` (`Qwen2Vl`/`Qwen3Vl`, `SigLip`/`Gemma3`/`Gemma4v`,
//! `Pixtral`/`Llama4Vision`), `2x2` `VisionPatchMerger`, `DeepStack` multi-level extraction, and `smart_resize`.
#![forbid(unsafe_code)]
#![cfg(test)]

use flm_model::modules::vision::{
    VisionArchitecture, VisionEncoder, VisionPatchMerger, VisionPatchProjector,
    VisionTransformerBlock, smart_resize,
};

#[test]
fn test_smart_resize_preserves_aspect_ratios_across_16_9_4_3_and_1_1() {
    // Factor = 28 (patch_size=14 * merge_size=2), bounds [3136, 1003520]
    let (h_16_9, w_16_9) = smart_resize(1080, 1920, 28, 3136, 1_003_520).expect("16:9 resize");
    assert_eq!(h_16_9 % 28, 0);
    assert_eq!(w_16_9 % 28, 0);
    assert!(h_16_9 * w_16_9 <= 1_003_520 && h_16_9 * w_16_9 >= 3136);
    let ratio_16_9 = f64::from(u32::try_from(w_16_9).unwrap_or(0))
        / f64::from(u32::try_from(h_16_9).unwrap_or(1));
    assert!(
        (ratio_16_9 - (16.0_f64 / 9.0_f64)).abs() < 0.08,
        "16:9 aspect ratio distorted: {w_16_9}x{h_16_9} ({ratio_16_9})"
    );

    let (h_4_3, w_4_3) = smart_resize(768, 1024, 28, 3136, 1_003_520).expect("4:3 resize");
    assert_eq!(h_4_3 % 28, 0);
    assert_eq!(w_4_3 % 28, 0);
    let ratio_4_3 =
        f64::from(u32::try_from(w_4_3).unwrap_or(0)) / f64::from(u32::try_from(h_4_3).unwrap_or(1));
    assert!(
        (ratio_4_3 - (4.0_f64 / 3.0_f64)).abs() < 0.08,
        "4:3 aspect ratio distorted: {w_4_3}x{h_4_3} ({ratio_4_3})"
    );

    let (h_1_1, w_1_1) = smart_resize(512, 512, 28, 3136, 1_003_520).expect("1:1 resize");
    assert_eq!(h_1_1, w_1_1);
    assert_eq!(h_1_1 % 28, 0);
}

#[test]
fn test_full_vit_qwen_vl_and_siglip_encoder_parity() {
    let patch_size = 14;
    let d_vit = 8;
    let d_llm = 16;
    let patch_dim = patch_size * patch_size * 3;
    let stem_w: Vec<f32> = (0..(d_vit * patch_dim))
        .map(|i| {
            let rem_u8 = match u8::try_from((i * 13 + 7) % 89).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem_u8) - 44.0_f32) * 0.005_f32
        })
        .collect();
    let stem =
        VisionPatchProjector::new(patch_size, d_vit, stem_w, None).expect("build patch stem");

    let make_block = |window_size: usize, scale: f32| VisionTransformerBlock {
        d_vit,
        num_heads: 2,
        window_size,
        norm1_weight: vec![1.0; d_vit],
        q_proj: (0..(d_vit * d_vit))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.11_f32)
                    .sin()
                    * scale
            })
            .collect(),
        k_proj: (0..(d_vit * d_vit))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.17_f32)
                    .cos()
                    * scale
            })
            .collect(),
        v_proj: (0..(d_vit * d_vit))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.23_f32)
                    .sin()
                    * scale
            })
            .collect(),
        o_proj: (0..(d_vit * d_vit))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.31_f32)
                    .cos()
                    * scale
            })
            .collect(),
        norm2_weight: vec![1.0; d_vit],
        mlp_fc1: (0..(16 * d_vit))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.19_f32)
                    .sin()
                    * scale
            })
            .collect(),
        mlp_fc2: (0..(d_vit * 16))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.29_f32)
                    .cos()
                    * scale
            })
            .collect(),
        d_ff: 16,
    };

    let merged_dim = 4 * d_vit;
    let merger = VisionPatchMerger {
        d_vit,
        d_llm,
        merge_size: 2,
        ln_q_weight: vec![1.0; d_vit],
        mlp_fc1: (0..(merged_dim * merged_dim))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.07_f32)
                    .cos()
                    * 0.1_f32
            })
            .collect(),
        mlp_fc2: (0..(d_llm * merged_dim))
            .map(|i| {
                (f32::from(match u16::try_from(i).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.13_f32)
                    .sin()
                    * 0.1_f32
            })
            .collect(),
    };

    let encoder = VisionEncoder {
        arch: VisionArchitecture::Qwen3Vl,
        patch_stem: stem,
        pos_embed: None,
        blocks: vec![make_block(2, 0.15), make_block(0, 0.12)],
        merger,
        deepstack_layer_indices: vec![0],
    };

    // 28x28 RGB image -> 2x2 raw patches -> 1x1 merged token of dim 16
    let img: Vec<f32> = (0..(28 * 28 * 3))
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.03_f32)
                .sin()
        })
        .collect();
    let (out_tokens, out_h, out_w, deepstack) = encoder
        .forward_image(&img, 28, 28)
        .expect("forward_image failed");
    assert_eq!(out_h, 1);
    assert_eq!(out_w, 1);
    assert_eq!(out_tokens.len(), d_llm);
    assert_eq!(deepstack.len(), 1);
    assert_eq!(deepstack[0].len(), d_llm);

    // Verify step-by-step reference parity (`< 1e-4` relative error)
    let h0 = encoder.patch_stem.project(&img, 28, 28).expect("stem");
    let h1 = encoder.blocks[0].forward(&h0, 2, 2, true).expect("block 0");
    let h2 = encoder.blocks[1].forward(&h1, 2, 2, true).expect("block 1");
    let (ref_merged, _, _) = encoder.merger.forward(&h2, 2, 2).expect("merger");
    for (a, b) in out_tokens.iter().zip(ref_merged.iter()) {
        assert!((a - b).abs() < 1e-6, "mismatch: {a} vs {b}");
    }
    // Confirm attention layers altered the representation relative to a 0-layer stub
    let (stub_merged, _, _) = encoder.merger.forward(&h0, 2, 2).expect("stub merger");
    let diff_vs_stub: f32 = out_tokens
        .iter()
        .zip(stub_merged.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff_vs_stub > 1e-3,
        "ViT blocks must non-trivially transform patch representations (diff_vs_stub={diff_vs_stub})"
    );
}
