// verification-level: V5
//! Physical/Mesa-Lavapipe Vulkan parity, persistent weight-cache reuse, single-submit command
//! batching, and `Weak<dyn ComputeDevice>` drop-safety suite for `ViT` & `Audio` GPU encoders (`L180.E`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_model::{
    loader::multimodal_loader::{AudioTower as CkptAudioTower, VisionTower as CkptVisionTower},
    modules::{
        Linear,
        audio::{
            AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioTransformerLayer,
            MultiHeadAudioLayerConfig,
        },
        vision_transformer::{
            VisionTransformerBlock, multimodal_gpu_submit_count, multimodal_gpu_weight_cache_hits,
            multimodal_gpu_weight_upload_count, prune_and_count_multimodal_weight_caches,
            reset_multimodal_gpu_telemetry,
        },
    },
    vision::{
        VisionMerger, VisionTower,
        block::VisionBlock,
        config::{VisionActFn, VisionConfig},
    },
};
use flm_ops::{kernels::pixel_unshuffle::PixelUnshuffleReduce, registry::KernelRegistry};
use flm_testkit::max_abs_diff;
use gpu_compute::{ComputeDevice, vulkan::Context};

const D_VIT: usize = 32;
const VIT_HEADS: usize = 4;
const VIT_HEAD_DIM: usize = 8;
const VIT_FF: usize = 64;
const GRID_H: usize = 4;
const GRID_W: usize = 4;
const PATCH_SIZE: usize = 2;
const RGB_CHANNELS: usize = 3;
const LLM_HIDDEN: usize = 48;

const AUDIO_MELS: usize = 16;
const AUDIO_D_MODEL: usize = 32;
const AUDIO_HEADS: usize = 4;
const AUDIO_PROJ_DIM: usize = 24;
const AUDIO_FRAMES_A: usize = 12;
const AUDIO_FRAMES_B: usize = 18;

const TOL_GPU_PARITY: f32 = 1e-4;
const LCG_MULT: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const LCG_XOR: u64 = 0x9E37_79B9_7F4A_7C15;

fn seeded_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ LCG_XOR;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(LCG_MULT).wrapping_add(LCG_INC);
        let [_, _, _, _, _, b5, b6, b7] = state.to_le_bytes();
        let raw24 = f32::from(u16::from_le_bytes([b6, b7])) * 256.0_f32 + f32::from(b5);
        let unit = (raw24 - 8_388_608.0_f32) / 8_388_608.0_f32;
        out.push(unit * scale);
    }
    out
}

fn seeded_linear(in_f: usize, out_f: usize, seed: u64, with_bias: bool) -> Linear {
    let w = seeded_f32(out_f * in_f, seed, 0.12);
    let b = with_bias.then(|| seeded_f32(out_f, seed.wrapping_add(99), 0.05));
    Linear::new(in_f, out_f, w, b)
}

fn make_vit_block(window_size: usize, seed: u64) -> VisionTransformerBlock {
    VisionTransformerBlock {
        d_vit: D_VIT,
        num_heads: VIT_HEADS,
        window_size,
        norm1_weight: seeded_f32(D_VIT, seed + 1, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect(),
        q_proj: seeded_f32(D_VIT * D_VIT, seed + 2, 0.15),
        k_proj: seeded_f32(D_VIT * D_VIT, seed + 3, 0.15),
        v_proj: seeded_f32(D_VIT * D_VIT, seed + 4, 0.15),
        o_proj: seeded_f32(D_VIT * D_VIT, seed + 5, 0.15),
        norm2_weight: seeded_f32(D_VIT, seed + 6, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect(),
        mlp_fc1: seeded_f32(VIT_FF * D_VIT, seed + 7, 0.12),
        mlp_fc2: seeded_f32(D_VIT * VIT_FF, seed + 8, 0.12),
        d_ff: VIT_FF,
    }
}

fn make_audio_layer(seed: u64, with_conformer: bool) -> AudioTransformerLayer {
    AudioTransformerLayer::new_multi_head(MultiHeadAudioLayerConfig {
        d_model: AUDIO_D_MODEL,
        num_heads: AUDIO_HEADS,
        q_proj: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL, seed + 1, 0.12),
        k_proj: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL, seed + 2, 0.12),
        v_proj: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL, seed + 3, 0.12),
        o_proj: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL, seed + 4, 0.12),
        ffn_weights: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL, seed + 5, 0.12),
        conformer_depthwise_conv: with_conformer
            .then(|| seeded_f32(AUDIO_D_MODEL * 3, seed + 6, 0.1)),
    })
}

fn make_audio_encoder(seed: u64) -> Result<AudioEncoder> {
    let conv1 = AudioConv1dLayer {
        in_channels: AUDIO_MELS,
        out_channels: AUDIO_D_MODEL,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        weights: seeded_f32(AUDIO_D_MODEL * AUDIO_MELS * 3, seed + 10, 0.1),
        bias: seeded_f32(AUDIO_D_MODEL, seed + 11, 0.04),
    };
    let conv2 = AudioConv1dLayer {
        in_channels: AUDIO_D_MODEL,
        out_channels: AUDIO_D_MODEL,
        kernel_size: 3,
        stride: 2,
        padding: 1,
        weights: seeded_f32(AUDIO_D_MODEL * AUDIO_D_MODEL * 3, seed + 20, 0.1),
        bias: seeded_f32(AUDIO_D_MODEL, seed + 21, 0.04),
    };
    let projector = AudioEncoderProjector::new(
        AUDIO_D_MODEL,
        LLM_HIDDEN,
        2,
        2,
        seeded_f32(LLM_HIDDEN * AUDIO_D_MODEL * 2, seed + 30, 0.1),
        Some(seeded_f32(LLM_HIDDEN, seed + 31, 0.03)),
    )
    .map_err(|e| Error::Config(e.to_string()))?;
    Ok(AudioEncoder {
        conv1,
        conv2,
        layers: vec![
            make_audio_layer(seed + 40, true),
            make_audio_layer(seed + 50, false),
        ],
        projector,
    })
}

fn init_vulkan() -> Result<(Arc<dyn ComputeDevice>, KernelRegistry)> {
    let vk = Arc::new(Context::new().map_err(|e| Error::Compute(e.to_string()))?);
    println!(
        "[L180.E ViT/Audio] Active Vulkan device: {}",
        vk.device_info().name
    );
    let dev: Arc<dyn ComputeDevice> = vk;
    let reg = KernelRegistry::new(Arc::clone(&dev))?;
    Ok((dev, reg))
}

#[test]
fn test_vit_blocks_and_towers_gpu_weight_cache_and_single_submit() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (_dev, registry) = init_vulkan()?;

    let num_patches = GRID_H * GRID_W;
    let img_a = seeded_f32(num_patches * D_VIT, 1001, 0.7);
    let img_b = seeded_f32(num_patches * D_VIT, 1002, 0.7);

    // 1. `VisionTransformerBlock`: global + windowed 2D-RoPE parity, 1 submit/block, 0 re-uploads on 2nd image.
    for (label, win_size, use_rope, seed) in [
        ("vit_global_rope", 0usize, true, 100u64),
        ("vit_windowed_rope", 2usize, true, 200u64),
        ("vit_global_norope", 0usize, false, 300u64),
    ] {
        let mut block = make_vit_block(win_size, seed);
        reset_multimodal_gpu_telemetry();
        let cpu_a = block
            .forward(&img_a, GRID_H, GRID_W, use_rope)
            .expect("ViT CPU forward A");
        let gpu_a = block
            .forward_gpu(&registry, &img_a, GRID_H, GRID_W, use_rope)
            .expect("ViT GPU forward A");
        assert!(
            max_abs_diff(&cpu_a, &gpu_a) < TOL_GPU_PARITY,
            "{label}: first-image CPU vs GPU diff {}",
            max_abs_diff(&cpu_a, &gpu_a)
        );
        assert_eq!(
            multimodal_gpu_submit_count(),
            1,
            "{label}: expected single GPU submit per ViT block"
        );
        assert_eq!(multimodal_gpu_weight_upload_count(), 1);

        reset_multimodal_gpu_telemetry();
        let cpu_b = block
            .forward(&img_b, GRID_H, GRID_W, use_rope)
            .expect("ViT CPU forward B");
        let gpu_b = block
            .forward_gpu(&registry, &img_b, GRID_H, GRID_W, use_rope)
            .expect("ViT GPU forward B");
        assert!(max_abs_diff(&cpu_b, &gpu_b) < TOL_GPU_PARITY);
        assert!(max_abs_diff(&gpu_a, &gpu_b) > 1e-2);
        assert_eq!(multimodal_gpu_submit_count(), 1);
        assert_eq!(
            multimodal_gpu_weight_upload_count(),
            0,
            "{label}: second image must reuse cached GPU block weights with 0 uploads"
        );
        assert_eq!(multimodal_gpu_weight_cache_hits(), 1);

        // Mutating a weight element must invalidate the content digest and never serve stale VRAM.
        block.q_proj[0] += 0.75;
        reset_multimodal_gpu_telemetry();
        let cpu_mut = block
            .forward(&img_b, GRID_H, GRID_W, use_rope)
            .expect("ViT CPU mutated");
        let gpu_mut = block
            .forward_gpu(&registry, &img_b, GRID_H, GRID_W, use_rope)
            .expect("ViT GPU mutated");
        assert!(max_abs_diff(&cpu_mut, &gpu_mut) < TOL_GPU_PARITY);
        assert_eq!(multimodal_gpu_weight_upload_count(), 1);
    }

    // 2. Full `VisionTower` (2 SwiGLU `VisionBlock`s + post_norm + unshuffle + MLP merger)
    //    and checkpoint `VisionTower` single-submit + weight cache reuse.
    let vcfg = VisionConfig {
        hidden_size: D_VIT,
        intermediate_size: VIT_FF,
        num_hidden_layers: 2,
        num_attention_heads: VIT_HEADS,
        head_dim: VIT_HEAD_DIM,
        patch_size: PATCH_SIZE,
        temporal_patch_size: 1,
        in_channels: RGB_CHANNELS,
        spatial_merge_size: 2,
        merger_reduce: PixelUnshuffleReduce::None,
        out_hidden_size: LLM_HIDDEN,
        act_fn: VisionActFn::Swiglu,
        window_size: Some(2),
    };
    let make_vblock = |s: u64| {
        VisionBlock::new(
            vcfg.clone(),
            (vec![1.0_f32; D_VIT], vec![1.0_f32; D_VIT]),
            (
                seeded_linear(D_VIT, D_VIT, s + 1, true),
                seeded_linear(D_VIT, D_VIT, s + 2, true),
                seeded_linear(D_VIT, D_VIT, s + 3, true),
                seeded_linear(D_VIT, D_VIT, s + 4, true),
            ),
            (
                seeded_linear(D_VIT, VIT_FF, s + 5, false),
                Some(seeded_linear(D_VIT, VIT_FF, s + 6, false)),
                seeded_linear(VIT_FF, D_VIT, s + 7, false),
            ),
        )
    };
    let merged_in = vcfg.merged_in_features();
    let vtower = VisionTower::new(
        vcfg.clone(),
        seeded_linear(vcfg.patch_dim(), D_VIT, 501, true),
        Some(seeded_f32(num_patches * D_VIT, 502, 0.05)),
        vec![make_vblock(510), make_vblock(530)],
        Some(vec![1.0_f32; D_VIT]),
        VisionMerger::Mlp {
            norm: vec![1.0_f32; merged_in],
            mlp0: seeded_linear(merged_in, VIT_FF, 550, true),
            mlp2: seeded_linear(VIT_FF, LLM_HIDDEN, 551, true),
        },
    );
    let raw_patches_first = seeded_f32(num_patches * vcfg.patch_dim(), 2001, 0.5);
    let raw_patches_second = seeded_f32(num_patches * vcfg.patch_dim(), 2002, 0.5);
    let host_tower_first = vtower.forward_cpu(&raw_patches_first, GRID_H, GRID_W)?;
    let dev_tower_first = vtower.forward_gpu(&registry, &raw_patches_first, GRID_H, GRID_W)?;
    assert!(max_abs_diff(&host_tower_first, &dev_tower_first) < TOL_GPU_PARITY);

    reset_multimodal_gpu_telemetry();
    let host_tower_second = vtower.forward_cpu(&raw_patches_second, GRID_H, GRID_W)?;
    let dev_tower_second = vtower.forward_gpu(&registry, &raw_patches_second, GRID_H, GRID_W)?;
    assert!(max_abs_diff(&host_tower_second, &dev_tower_second) < TOL_GPU_PARITY);
    assert_eq!(
        multimodal_gpu_weight_upload_count(),
        0,
        "VisionTower second image must incur 0 weight uploads"
    );
    assert_eq!(
        multimodal_gpu_submit_count(),
        1,
        "VisionTower runs stem+blocks+post_norm+merger in 1 single submit"
    );

    let ckpt_vt = CkptVisionTower {
        d_vit: D_VIT,
        hidden_size: LLM_HIDDEN,
        patch_size: PATCH_SIZE,
        input_proj_weight: seeded_f32(D_VIT * vcfg.patch_dim(), 601, 0.12),
        std_bias: Some(seeded_f32(D_VIT, 602, 0.03)),
        std_scale: None,
        pos_embed: Some(seeded_f32(num_patches * D_VIT, 603, 0.04)),
        blocks: vec![make_vit_block(0, 610), make_vit_block(2, 620)],
        embed_vision_weight: seeded_f32(LLM_HIDDEN * D_VIT, 630, 0.12),
    };
    let img_w = GRID_W * PATCH_SIZE;
    let img_h = GRID_H * PATCH_SIZE;
    let rgb_first = seeded_f32(img_w * img_h * RGB_CHANNELS, 2101, 0.6);
    let rgb_second = seeded_f32(img_w * img_h * RGB_CHANNELS, 2102, 0.6);
    assert!(
        max_abs_diff(
            &ckpt_vt.forward_cpu(&rgb_first, img_w, img_h)?,
            &ckpt_vt.forward_gpu(&registry, &rgb_first, img_w, img_h)?
        ) < TOL_GPU_PARITY
    );
    reset_multimodal_gpu_telemetry();
    assert!(
        max_abs_diff(
            &ckpt_vt.forward_cpu(&rgb_second, img_w, img_h)?,
            &ckpt_vt.forward_gpu(&registry, &rgb_second, img_w, img_h)?
        ) < TOL_GPU_PARITY
    );
    assert_eq!(multimodal_gpu_submit_count(), 1);
    assert_eq!(multimodal_gpu_weight_upload_count(), 0);
    Ok(())
}

#[test]
fn test_audio_encoders_gpu_weight_cache_single_submit_and_weak_device_drop() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (_dev, registry) = init_vulkan()?;
    let num_patches = GRID_H * GRID_W;
    let img_a = seeded_f32(num_patches * D_VIT, 1001, 0.7);

    // 1. `AudioEncoder` & `AudioTower`: 1 submit across entire encoder + 0 weight uploads even when frame count changes!
    let audio_enc = make_audio_encoder(700)?;
    let mel_short = seeded_f32(AUDIO_FRAMES_A * AUDIO_MELS, 3001, 0.5);
    let mel_long = seeded_f32(AUDIO_FRAMES_B * AUDIO_MELS, 3002, 0.5);

    reset_multimodal_gpu_telemetry();
    let (host_enc_short, host_short_tokens) = audio_enc
        .forward_mel(&mel_short, AUDIO_FRAMES_A)
        .expect("audio CPU short");
    let (dev_enc_short, dev_short_tokens) = audio_enc
        .forward_mel_gpu(&registry, &mel_short, AUDIO_FRAMES_A)
        .expect("audio GPU short");
    assert_eq!(host_short_tokens, dev_short_tokens);
    assert!(max_abs_diff(&host_enc_short, &dev_enc_short) < TOL_GPU_PARITY);
    assert_eq!(multimodal_gpu_submit_count(), 1);
    assert!(multimodal_gpu_weight_upload_count() > 0);

    reset_multimodal_gpu_telemetry();
    let (host_enc_long, host_long_tokens) = audio_enc
        .forward_mel(&mel_long, AUDIO_FRAMES_B)
        .expect("audio CPU long");
    let (dev_enc_long, dev_long_tokens) = audio_enc
        .forward_mel_gpu(&registry, &mel_long, AUDIO_FRAMES_B)
        .expect("audio GPU long");
    assert_eq!(host_long_tokens, dev_long_tokens);
    assert_ne!(host_short_tokens, host_long_tokens);
    assert!(max_abs_diff(&host_enc_long, &dev_enc_long) < TOL_GPU_PARITY);
    assert_eq!(
        multimodal_gpu_submit_count(),
        1,
        "entire AudioEncoder (conv1+conv2+2 layers+projector) must execute in 1 submit"
    );
    assert_eq!(
        multimodal_gpu_weight_upload_count(),
        0,
        "AudioEncoder must reuse cached conv/attention/conformer/projector weights across variable clip lengths"
    );
    assert!(multimodal_gpu_weight_cache_hits() >= 5);

    let audio_tower = CkptAudioTower {
        d_model: AUDIO_D_MODEL,
        audio_proj_dim: AUDIO_PROJ_DIM,
        hidden_size: LLM_HIDDEN,
        conv1: audio_enc.conv1.clone(),
        conv2: audio_enc.conv2.clone(),
        layers: vec![make_audio_layer(810, true)],
        output_proj_weight: seeded_f32(AUDIO_PROJ_DIM * AUDIO_D_MODEL, 820, 0.12),
        output_proj_bias: seeded_f32(AUDIO_PROJ_DIM, 821, 0.04),
        embed_audio_weight: seeded_f32(LLM_HIDDEN * AUDIO_PROJ_DIM, 822, 0.12),
    };
    let (host_twr_short, host_twr_short_len) =
        audio_tower.forward_cpu(&mel_short, AUDIO_FRAMES_A)?;
    let (dev_twr_short, dev_twr_short_len) =
        audio_tower.forward_gpu(&registry, &mel_short, AUDIO_FRAMES_A)?;
    assert_eq!(host_twr_short_len, dev_twr_short_len);
    assert!(max_abs_diff(&host_twr_short, &dev_twr_short) < TOL_GPU_PARITY);

    reset_multimodal_gpu_telemetry();
    let (host_twr_long, host_twr_long_len) = audio_tower.forward_cpu(&mel_long, AUDIO_FRAMES_B)?;
    let (dev_twr_long, dev_twr_long_len) =
        audio_tower.forward_gpu(&registry, &mel_long, AUDIO_FRAMES_B)?;
    assert_eq!(host_twr_long_len, dev_twr_long_len);
    assert!(max_abs_diff(&host_twr_long, &dev_twr_long) < TOL_GPU_PARITY);
    assert_eq!(multimodal_gpu_submit_count(), 1);
    assert_eq!(multimodal_gpu_weight_upload_count(), 0);

    // 4. Weak<dyn ComputeDevice> safety: dropping an ephemeral device must never stay pinned in cache.
    let baseline_entries = prune_and_count_multimodal_weight_caches()?;
    {
        let (ephemeral_dev, ephemeral_reg) = init_vulkan()?;
        let weak_ephemeral = Arc::downgrade(&ephemeral_dev);
        let probe_block = make_vit_block(0, 999);
        let ep_out = probe_block
            .forward_gpu(&ephemeral_reg, &img_a, GRID_H, GRID_W, true)
            .expect("ephemeral ViT");
        assert_eq!(ep_out.len(), num_patches * D_VIT);
        let ep_audio = audio_enc
            .forward_mel_gpu(&ephemeral_reg, &mel_short, AUDIO_FRAMES_A)
            .expect("ephemeral audio");
        assert_eq!(ep_audio.1, host_short_tokens);
        let with_ephemeral = prune_and_count_multimodal_weight_caches()?;
        assert!(with_ephemeral > baseline_entries);
        drop(ephemeral_reg);
        drop(ephemeral_dev);
        assert_eq!(
            weak_ephemeral.strong_count(),
            0,
            "multimodal weight caches must never retain a strong reference to a dropped ComputeDevice"
        );
    }
    let after_drop = prune_and_count_multimodal_weight_caches()?;
    assert_eq!(
        after_drop, baseline_entries,
        "all cached GPU buffers for dropped device must be pruned immediately"
    );

    Ok(())
}
