//! Unit tests verifying CPU vs. Vulkan/WGPU GPU numerical parity for
//! [`VisionTransformerBlock`] and [`VisionTower`] (`L172.D.1`).

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Result;
use flm_ops::{kernels::pixel_unshuffle::PixelUnshuffleReduce, registry::KernelRegistry};
use flm_testkit::{
    DEVICE_NAME_CPU, devices_under_test, gpu::serial_guard, tolerance::max_abs_diff,
};

use super::VisionTransformerBlock;
use crate::{
    modules::Linear,
    vision::{
        VisionMerger, VisionTower,
        block::VisionBlock,
        config::{VisionActFn, VisionConfig},
    },
};

const PARITY_TOL: f32 = 1.0e-4;
const SEED_VIT_BLOCK: u64 = 0x5170_B10C_4201;
const SEED_VIT_HEAD6: u64 = 0x5170_6EAD_6604;
const SEED_VISION_TOWER: u64 = 0x70E2_A110_8802;
const SEED_CKPT_TOWER: u64 = 0xC497_70E2_3303;

pub(crate) fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _idx in 0..len {
        let raw = u16::try_from(rng.next() & 0xFFFF).expect("masked 16-bit");
        out.push((f32::from(raw) / 32_768.0_f32 - 1.0_f32) * scale);
    }
    out
}

pub(crate) fn for_each_test_registry(
    mut check: impl FnMut(&str, &KernelRegistry) -> Result<()>,
) -> Result<()> {
    let mut tested_real_gpu = false;
    for dev in devices_under_test() {
        if dev.name != DEVICE_NAME_CPU {
            tested_real_gpu = true;
        }
        let registry = KernelRegistry::new(dev.device)?;
        check(dev.name, &registry)?;
    }
    assert!(
        tested_real_gpu,
        "expected Vulkan or WGPU device in test suite"
    );
    Ok(())
}

fn build_seeded_vit_block(
    rng: &mut RomuDuoJrRand,
    d_vit: usize,
    num_heads: usize,
    d_ff: usize,
    window_size: usize,
) -> VisionTransformerBlock {
    VisionTransformerBlock {
        d_vit,
        num_heads,
        window_size,
        norm1_weight: seeded_vec(rng, d_vit, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect(),
        q_proj: seeded_vec(rng, d_vit * d_vit, 0.25),
        k_proj: seeded_vec(rng, d_vit * d_vit, 0.25),
        v_proj: seeded_vec(rng, d_vit * d_vit, 0.25),
        o_proj: seeded_vec(rng, d_vit * d_vit, 0.25),
        norm2_weight: seeded_vec(rng, d_vit, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect(),
        mlp_fc1: seeded_vec(rng, d_ff * d_vit, 0.2),
        mlp_fc2: seeded_vec(rng, d_vit * d_ff, 0.2),
        d_ff,
    }
}

fn build_seeded_linear(
    rng: &mut RomuDuoJrRand,
    in_f: usize,
    out_f: usize,
    with_bias: bool,
) -> Linear {
    let w = seeded_vec(rng, out_f * in_f, 0.22);
    let b = if with_bias {
        Some(seeded_vec(rng, out_f, 0.08))
    } else {
        None
    };
    Linear::new(in_f, out_f, w, b)
}

#[test]
fn test_vit_block_forward_gpu_matches_cpu_full_and_windowed() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_VIT_BLOCK);
    let (d_vit, num_heads, d_ff, grid_h, grid_w) = (16, 2, 32, 4, 4);
    let hidden = seeded_vec(&mut rng, grid_h * grid_w * d_vit, 0.8);

    let full_block = build_seeded_vit_block(&mut rng, d_vit, num_heads, d_ff, 0);
    let win_block = build_seeded_vit_block(&mut rng, d_vit, num_heads, d_ff, 2);

    let cpu_full = full_block
        .forward(&hidden, grid_h, grid_w, true)
        .expect("CPU full ViT forward");
    let cpu_win = win_block
        .forward(&hidden, grid_h, grid_w, true)
        .expect("CPU windowed ViT forward");
    let cpu_norope = full_block
        .forward(&hidden, grid_h, grid_w, false)
        .expect("CPU no-RoPE ViT forward");

    for_each_test_registry(|dev_name, registry| {
        let gpu_full = full_block
            .forward_gpu(registry, &hidden, grid_h, grid_w, true)
            .expect("GPU full ViT forward");
        let gpu_win = win_block
            .forward_gpu(registry, &hidden, grid_h, grid_w, true)
            .expect("GPU windowed ViT forward");
        let gpu_norope = full_block
            .forward_gpu(registry, &hidden, grid_h, grid_w, false)
            .expect("GPU no-RoPE ViT forward");

        let diff_full = max_abs_diff(&cpu_full, &gpu_full);
        let diff_win = max_abs_diff(&cpu_win, &gpu_win);
        let diff_norope = max_abs_diff(&cpu_norope, &gpu_norope);
        assert!(
            diff_full < PARITY_TOL,
            "[{dev_name}] ViT full block diff {diff_full} >= {PARITY_TOL}",
        );
        assert!(
            diff_win < PARITY_TOL,
            "[{dev_name}] ViT windowed block diff {diff_win} >= {PARITY_TOL}",
        );
        assert!(
            diff_norope < PARITY_TOL,
            "[{dev_name}] ViT no-RoPE block diff {diff_norope} >= {PARITY_TOL}",
        );
        Ok(())
    })
}

#[test]
fn test_vit_rope_2d_head_dim_6_gpu_matches_cpu_interleaved_and_neox() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_VIT_HEAD6);
    let (d_vit, num_heads, head_dim, d_ff, grid_h, grid_w) = (12, 2, 6, 18, 4, 4);
    let hidden = seeded_vec(&mut rng, grid_h * grid_w * d_vit, 0.85);
    let vit_block = build_seeded_vit_block(&mut rng, d_vit, num_heads, d_ff, 2);
    let cpu_vit = vit_block
        .forward(&hidden, grid_h, grid_w, true)
        .expect("CPU head_dim=6 ViT forward");
    let cpu_vit_norope = vit_block
        .forward(&hidden, grid_h, grid_w, false)
        .expect("CPU head_dim=6 ViT no-rope forward");
    assert!(
        max_abs_diff(&cpu_vit, &cpu_vit_norope) > 1.0e-3,
        "head_dim=6 2D RoPE must nontrivially rotate Q/K"
    );

    let cfg = VisionConfig {
        patch_size: 2,
        temporal_patch_size: 1,
        in_channels: 3,
        hidden_size: d_vit,
        intermediate_size: d_ff,
        num_hidden_layers: 1,
        num_attention_heads: num_heads,
        head_dim,
        spatial_merge_size: 2,
        out_hidden_size: 10,
        act_fn: VisionActFn::GeluTanh,
        merger_reduce: PixelUnshuffleReduce::None,
        window_size: Some(2),
    };
    let patch_dim = cfg.patch_dim();
    let patch_embed = build_seeded_linear(&mut rng, patch_dim, d_vit, true);
    let n1: Vec<f32> = seeded_vec(&mut rng, d_vit, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let n2: Vec<f32> = seeded_vec(&mut rng, d_vit, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let neox_block = VisionBlock::new(
        cfg.clone(),
        (n1, n2),
        (
            build_seeded_linear(&mut rng, d_vit, d_vit, true),
            build_seeded_linear(&mut rng, d_vit, d_vit, true),
            build_seeded_linear(&mut rng, d_vit, d_vit, true),
            build_seeded_linear(&mut rng, d_vit, d_vit, true),
        ),
        (
            build_seeded_linear(&mut rng, d_vit, d_ff, true),
            None,
            build_seeded_linear(&mut rng, d_ff, d_vit, true),
        ),
    );
    let merged_in = cfg.merged_in_features();
    let merger = VisionMerger::Linear {
        proj: build_seeded_linear(&mut rng, merged_in, cfg.out_hidden_size, true),
    };
    let tower = VisionTower::new(cfg, patch_embed, None, vec![neox_block], None, merger);
    let raw_patches = seeded_vec(&mut rng, grid_h * grid_w * patch_dim, 0.75);
    let cpu_tower = tower.forward_cpu(&raw_patches, grid_h, grid_w)?;

    let mut short_o_block = vit_block.clone();
    short_o_block.o_proj.truncate(3);

    for_each_test_registry(|dev_name, registry| {
        let gpu_vit = vit_block
            .forward_gpu(registry, &hidden, grid_h, grid_w, true)
            .expect("GPU head_dim=6 ViT forward");
        let vit_diff = max_abs_diff(&cpu_vit, &gpu_vit);
        assert!(
            vit_diff < PARITY_TOL,
            "[{dev_name}] head_dim=6 ViT interleaved 2D-RoPE diff {vit_diff} >= {PARITY_TOL}",
        );

        let gpu_tower = tower.forward_gpu(registry, &raw_patches, grid_h, grid_w)?;
        let tower_diff = max_abs_diff(&cpu_tower, &gpu_tower);
        assert!(
            tower_diff < PARITY_TOL,
            "[{dev_name}] head_dim=6 VisionTower NeoX 2D-RoPE diff {tower_diff} >= {PARITY_TOL}",
        );

        let err = short_o_block
            .forward_gpu(registry, &hidden, grid_h, grid_w, true)
            .expect_err("truncated o_proj must surface VisionError::Compute");
        assert!(
            matches!(err, super::VisionError::Compute(_)),
            "[{dev_name}] expected VisionError::Compute, got {err:?}",
        );
        Ok(())
    })
}

#[test]
fn test_vision_tower_forward_gpu_matches_cpu_swiglu_and_gelu() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_VISION_TOWER);
    let cfg = VisionConfig {
        patch_size: 2,
        temporal_patch_size: 1,
        in_channels: 3,
        hidden_size: 16,
        intermediate_size: 24,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        head_dim: 8,
        spatial_merge_size: 2,
        out_hidden_size: 12,
        act_fn: VisionActFn::Swiglu,
        merger_reduce: PixelUnshuffleReduce::None,
        window_size: Some(2),
    };
    let patch_dim = cfg.patch_dim();
    let patch_embed = build_seeded_linear(&mut rng, patch_dim, cfg.hidden_size, true);
    let mut blocks = Vec::new();
    for layer_idx in 0..cfg.num_hidden_layers {
        let mut b_cfg = cfg.clone();
        if layer_idx == 1 {
            b_cfg.act_fn = VisionActFn::GeluErf;
            b_cfg.window_size = None;
        }
        let n1: Vec<f32> = seeded_vec(&mut rng, cfg.hidden_size, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let n2: Vec<f32> = seeded_vec(&mut rng, cfg.hidden_size, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let q = build_seeded_linear(&mut rng, cfg.hidden_size, cfg.hidden_size, true);
        let k = build_seeded_linear(&mut rng, cfg.hidden_size, cfg.hidden_size, true);
        let v = build_seeded_linear(&mut rng, cfg.hidden_size, cfg.hidden_size, true);
        let o = build_seeded_linear(&mut rng, cfg.hidden_size, cfg.hidden_size, true);
        let fc1 = build_seeded_linear(&mut rng, cfg.hidden_size, cfg.intermediate_size, true);
        let up = Some(build_seeded_linear(
            &mut rng,
            cfg.hidden_size,
            cfg.intermediate_size,
            true,
        ));
        let fc2 = build_seeded_linear(&mut rng, cfg.intermediate_size, cfg.hidden_size, true);
        blocks.push(VisionBlock::new(
            b_cfg,
            (n1, n2),
            (q, k, v, o),
            (fc1, up, fc2),
        ));
    }
    let merged_in = cfg.merged_in_features();
    let merger = VisionMerger::Mlp {
        norm: vec![1.05_f32; merged_in],
        mlp0: build_seeded_linear(&mut rng, merged_in, merged_in, true),
        mlp2: build_seeded_linear(&mut rng, merged_in, cfg.out_hidden_size, true),
    };
    let (grid_h, grid_w) = (4, 4);
    let pos_embed = Some(seeded_vec(&mut rng, grid_h * grid_w * cfg.hidden_size, 0.1));
    let post_norm = Some(vec![0.95_f32; cfg.hidden_size]);
    let tower = VisionTower::new(cfg, patch_embed, pos_embed, blocks, post_norm, merger);

    let raw_patches = seeded_vec(&mut rng, grid_h * grid_w * patch_dim, 0.75);
    let cpu_out = tower.forward_cpu(&raw_patches, grid_h, grid_w)?;

    for_each_test_registry(|dev_name, registry| {
        let gpu_out = tower.forward_gpu(registry, &raw_patches, grid_h, grid_w)?;
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < PARITY_TOL,
            "[{dev_name}] VisionTower forward_gpu diff {diff} >= {PARITY_TOL}",
        );
        Ok(())
    })
}

#[test]
fn test_checkpoint_vision_tower_forward_gpu_matches_cpu() -> Result<()> {
    let _guard = serial_guard();
    let mut rng = RomuDuoJrRand::with_seed(SEED_CKPT_TOWER);
    let (patch_size, d_vit, hidden_size) = (4, 16, 12);
    let patch_dim = patch_size * patch_size * 3;
    let tower = crate::loader::multimodal_loader::VisionTower {
        patch_size,
        d_vit,
        hidden_size,
        input_proj_weight: seeded_vec(&mut rng, d_vit * patch_dim, 0.2),
        std_scale: None,
        std_bias: Some(seeded_vec(&mut rng, d_vit, 0.05)),
        pos_embed: Some(seeded_vec(&mut rng, 9 * d_vit, 0.1)),
        blocks: vec![
            build_seeded_vit_block(&mut rng, d_vit, 2, 24, 0),
            build_seeded_vit_block(&mut rng, d_vit, 2, 24, 2),
        ],
        embed_vision_weight: seeded_vec(&mut rng, hidden_size * d_vit, 0.2),
    };
    let (width, height) = (12, 12);
    let rgb = seeded_vec(&mut rng, width * height * 3, 0.9);
    let cpu_out = tower.forward_cpu(&rgb, width, height)?;

    for_each_test_registry(|dev_name, registry| {
        let gpu_out = tower.forward_gpu(registry, &rgb, width, height)?;
        let diff = max_abs_diff(&cpu_out, &gpu_out);
        assert!(
            diff < PARITY_TOL,
            "[{dev_name}] checkpoint VisionTower diff {diff} >= {PARITY_TOL}",
        );
        Ok(())
    })
}
