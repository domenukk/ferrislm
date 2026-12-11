// verification-level: V5
//! V5 integration and physical GPU telemetry tests for `L180.E` Deliverable 2.
//!
//! Verifies persistent weak-device weight caches (zero warm weight re-uploads, zero `VkDevice`
//! retention) and single-submit wave-batched GPU execution (`1` command submission per pass).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use flm_model::{
    arch::QwenNamer,
    loader::multimodal_loader::{
        load_checkpoint_audio_tower_if_present, load_checkpoint_vision_tower_if_present,
    },
    modules::{
        audio::{
            AudioConv1dLayer, AudioEncoder, AudioEncoderProjector, AudioTransformerLayer,
            MultiHeadAudioLayerConfig,
        },
        vision::{
            VisionArchitecture, VisionEncoder, VisionPatchMerger, VisionPatchProjector,
            VisionTransformerBlock,
        },
        vision_transformer::{
            audio_gpu_submissions_last_call, audio_gpu_submissions_total,
            audio_gpu_weight_upload_bytes_total, reset_audio_gpu_telemetry,
            reset_vit_gpu_telemetry, vit_gpu_submissions_last_call, vit_gpu_submissions_total,
            vit_gpu_weight_upload_bytes_total,
        },
    },
    vision::{VisionActFn, VisionConfig, VisionTower, generate_grid_coords},
};
use flm_ops::{kernels::pixel_unshuffle::PixelUnshuffleReduce, registry::KernelRegistry};
use flm_safetensors::SafeTensors;
use flm_testkit::gpu::{DEVICE_NAME_VULKAN, require_gpu_env, warn_gpu_skip};
use gpu_compute::{
    BackendKind, BufferDesc, ComputeDevice, ComputeKernel, DeviceCaps, DeviceError, KernelSpec,
    MemoryUsage, ReadbackTicket, buffer::DeviceBuffer, recorder::CommandRecorder, vulkan::Context,
};

static TELEMETRY_MUTEX: Mutex<()> = Mutex::new(());

const PATCH_SIZE: usize = 14;
const RGB_CHANNELS: usize = 3;
const VIT_GRID_SIDE: usize = 6;
const VIT_D_MODEL: usize = 64;
const VIT_D_FF: usize = 128;
const VIT_NUM_HEADS: usize = 4;
const VIT_NUM_LAYERS: usize = 4;
const VIT_WINDOW_SIZE: usize = 2;
const VIT_MERGE_SIZE: usize = 2;
const MERGED_SPATIAL_FACTOR: usize = 4;
const LLM_HIDDEN_SIZE: usize = 128;
const CHECKPOINT_VIT_LAYERS: usize = 3;
const CHECKPOINT_D_VIT: usize = 128;
const CHECKPOINT_VIT_PATCH_SIZE: usize = 4;
const CHECKPOINT_VIT_GRID_SIDE: usize = 4;
const QUANT_GROUP_SIZE: usize = 64;

const AUDIO_N_MELS: usize = 80;
const AUDIO_CONV_KERNEL: usize = 3;
const AUDIO_CONV_PADDING: usize = 1;
const AUDIO_CONV1_STRIDE: usize = 1;
const AUDIO_CONV2_STRIDE: usize = 2;
const AUDIO_D_MODEL: usize = 128;
const AUDIO_PROJ_DIM: usize = 96;
const AUDIO_NUM_HEADS: usize = 4;
const AUDIO_NUM_LAYERS: usize = 3;
const AUDIO_MEL_FRAMES: usize = 24;
const AUDIO_CONFORMER_KERNEL: usize = 3;

const WARM_REPEATS: usize = 3;
const EXPECTED_SUBMISSIONS_PER_CALL: u64 = 1;
const PARITY_REL_TOL: f32 = 2e-4;
const PARITY_ABS_FLOOR: f32 = 1e-4;
const WEIGHT_SCALE_SMALL: f32 = 0.025;
const INPUT_SCALE_SMALL: f32 = 0.2;
const SIN_PHASE_A: f32 = 0.13;
const SIN_PHASE_B: f32 = 0.19;
const SIN_PHASE_C: f32 = 0.29;
const SIN_PHASE_D: f32 = 0.37;
const SAFETENSORS_LEN_PREFIX_BYTES: usize = 8;

fn seeded_vec(len: usize, phase: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let idx = f32::from(u16::try_from(i % 4093).expect("fits u16"));
            (idx * phase + 0.5).sin() * scale
        })
        .collect()
}

fn assert_parity(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut max_ref = 0.0_f32;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output");
        let diff = (a - b).abs();
        let bound = PARITY_ABS_FLOOR.max(b.abs() * PARITY_REL_TOL);
        assert!(
            diff <= bound,
            "{label}: element mismatch actual={a} expected={b} diff={diff} bound={bound}"
        );
        max_ref = max_ref.max(b.abs());
    }
    assert!(max_ref > 0.0, "{label}: degenerate all-zero output");
}

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "Vulkan compute context required by FLM_REQUIRE_GPU=1 but unavailable: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

fn build_f32_safetensors(entries: &[(&str, &[usize], &[f32])]) -> Arc<SafeTensors> {
    let mut data = Vec::new();
    let mut header_entries = Vec::with_capacity(entries.len());
    for &(name, shape, values) in entries {
        let start = data.len();
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_len = u64::try_from(header_json.len()).expect("safetensors header fits in u64");
    let mut raw = Vec::with_capacity(SAFETENSORS_LEN_PREFIX_BYTES + header_json.len() + data.len());
    raw.extend_from_slice(&header_len.to_le_bytes());
    raw.extend_from_slice(header_json.as_bytes());
    raw.extend_from_slice(&data);
    Arc::new(SafeTensors::from_bytes(&raw).expect("parse synthetic safetensors"))
}

fn build_vit_block(
    d_vit: usize,
    num_heads: usize,
    d_ff: usize,
    window_size: usize,
    seed: f32,
) -> VisionTransformerBlock {
    VisionTransformerBlock {
        d_vit,
        num_heads,
        window_size,
        norm1_weight: vec![1.0_f32; d_vit],
        q_proj: seeded_vec(d_vit * d_vit, SIN_PHASE_A + seed, WEIGHT_SCALE_SMALL),
        k_proj: seeded_vec(d_vit * d_vit, SIN_PHASE_B + seed, WEIGHT_SCALE_SMALL),
        v_proj: seeded_vec(d_vit * d_vit, SIN_PHASE_C + seed, WEIGHT_SCALE_SMALL),
        o_proj: seeded_vec(d_vit * d_vit, SIN_PHASE_D + seed, WEIGHT_SCALE_SMALL),
        norm2_weight: vec![1.0_f32; d_vit],
        mlp_fc1: seeded_vec(d_ff * d_vit, SIN_PHASE_A * 1.5 + seed, WEIGHT_SCALE_SMALL),
        mlp_fc2: seeded_vec(d_vit * d_ff, SIN_PHASE_B * 1.5 + seed, WEIGHT_SCALE_SMALL),
        d_ff,
    }
}

#[test]
fn test_vit_encoder_projector_persistent_weights_single_submit_and_weak_device_release() {
    let _guard = TELEMETRY_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(device) = acquire_vulkan_device() else {
        return;
    };
    let weak_device = Arc::downgrade(&device);
    let registry = KernelRegistry::new(Arc::clone(&device)).expect("compile KernelRegistry");

    let patch_dim = PATCH_SIZE * PATCH_SIZE * RGB_CHANNELS;
    let stem = VisionPatchProjector::new(
        PATCH_SIZE,
        VIT_D_MODEL,
        seeded_vec(VIT_D_MODEL * patch_dim, SIN_PHASE_A, WEIGHT_SCALE_SMALL),
        Some(seeded_vec(VIT_D_MODEL, SIN_PHASE_B, WEIGHT_SCALE_SMALL)),
    )
    .expect("build VisionPatchProjector");

    let blocks: Vec<VisionTransformerBlock> = (0..VIT_NUM_LAYERS)
        .map(|layer_idx| {
            let win = if layer_idx % 2 == 0 {
                VIT_WINDOW_SIZE
            } else {
                0
            };
            let seed = f32::from(u8::try_from(layer_idx).expect("fits u8")) * 0.03;
            build_vit_block(VIT_D_MODEL, VIT_NUM_HEADS, VIT_D_FF, win, seed)
        })
        .collect();
    let merged_dim = MERGED_SPATIAL_FACTOR * VIT_D_MODEL;
    let merger = VisionPatchMerger {
        d_vit: VIT_D_MODEL,
        d_llm: LLM_HIDDEN_SIZE,
        merge_size: VIT_MERGE_SIZE,
        ln_q_weight: vec![1.0_f32; VIT_D_MODEL],
        mlp_fc1: seeded_vec(merged_dim * merged_dim, SIN_PHASE_C, WEIGHT_SCALE_SMALL),
        mlp_fc2: seeded_vec(
            LLM_HIDDEN_SIZE * merged_dim,
            SIN_PHASE_D,
            WEIGHT_SCALE_SMALL,
        ),
    };
    let encoder = VisionEncoder {
        arch: VisionArchitecture::Qwen3Vl,
        patch_stem: stem.clone(),
        pos_embed: Some(seeded_vec(
            VIT_GRID_SIDE * VIT_GRID_SIDE * VIT_D_MODEL,
            SIN_PHASE_A,
            WEIGHT_SCALE_SMALL,
        )),
        blocks,
        merger,
        deepstack_layer_indices: Vec::new(),
    };

    let width = VIT_GRID_SIDE * PATCH_SIZE;
    let height = VIT_GRID_SIDE * PATCH_SIZE;
    let rgb = seeded_vec(
        width * height * RGB_CHANNELS,
        SIN_PHASE_B,
        INPUT_SCALE_SMALL,
    );
    let cpu_out = encoder
        .forward_image(&rgb, width, height)
        .expect("CPU VisionEncoder::forward_image");
    let cpu_proj = stem
        .project(&rgb, width, height)
        .expect("CPU VisionPatchProjector::project");

    // 1. VisionPatchProjector single-submit + zero warm weight upload
    reset_vit_gpu_telemetry();
    let gpu_proj_cold = stem
        .project_gpu(&registry, &rgb, width, height)
        .expect("GPU VisionPatchProjector::project_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    let proj_cold_bytes = vit_gpu_weight_upload_bytes_total();
    assert!(
        proj_cold_bytes > 0,
        "cold projector call must upload weights"
    );
    assert_parity(
        &gpu_proj_cold,
        &cpu_proj,
        "VisionPatchProjector::project_gpu",
    );

    let gpu_proj_tensor = stem
        .project_tensor_gpu(&registry, &rgb, width, height)
        .expect("GPU VisionPatchProjector::project_tensor_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(
        vit_gpu_weight_upload_bytes_total(),
        proj_cold_bytes,
        "warm VisionPatchProjector::project_tensor_gpu must upload 0 weight bytes"
    );
    let gpu_proj_tensor_host = gpu_proj_tensor
        .read_f32()
        .expect("read projector GpuTensor");
    assert_parity(
        &gpu_proj_tensor_host,
        &cpu_proj,
        "VisionPatchProjector::project_tensor_gpu",
    );
    drop(gpu_proj_tensor);

    // 2. Full multi-layer VisionEncoder single-submit + zero warm weight upload + timing
    reset_vit_gpu_telemetry();
    let t_cold_start = Instant::now();
    let gpu_enc_cold = encoder
        .forward_image_gpu(&registry, &rgb, width, height)
        .expect("cold VisionEncoder::forward_image_gpu");
    let cold_us = t_cold_start.elapsed().as_micros();
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(vit_gpu_submissions_total(), EXPECTED_SUBMISSIONS_PER_CALL);
    let enc_cold_bytes = vit_gpu_weight_upload_bytes_total();
    assert!(
        enc_cold_bytes > 0,
        "cold VisionEncoder must upload weights once"
    );
    assert_parity(
        &gpu_enc_cold.0,
        &cpu_out.0,
        "VisionEncoder::forward_image_gpu",
    );

    let mut warm_total_us = 0_u128;
    for iter in 0..WARM_REPEATS {
        let rgb_variant = seeded_vec(
            width * height * RGB_CHANNELS,
            SIN_PHASE_C + f32::from(u8::try_from(iter).expect("fits u8")) * 0.05,
            INPUT_SCALE_SMALL,
        );
        let t_warm = Instant::now();
        let (gpu_tensor, grid_h, grid_w, _deepstack) = encoder
            .forward_tensor_gpu(&registry, &rgb_variant, width, height)
            .expect("warm VisionEncoder::forward_tensor_gpu");
        warm_total_us += t_warm.elapsed().as_micros();
        assert_eq!(grid_h, VIT_GRID_SIDE.div_euclid(VIT_MERGE_SIZE));
        assert_eq!(grid_w, VIT_GRID_SIDE.div_euclid(VIT_MERGE_SIZE));
        assert_eq!(
            vit_gpu_submissions_last_call(),
            EXPECTED_SUBMISSIONS_PER_CALL,
            "warm VisionEncoder pass #{iter} must execute in 1 submission"
        );
        assert_eq!(
            vit_gpu_weight_upload_bytes_total(),
            enc_cold_bytes,
            "warm VisionEncoder pass #{iter} must upload 0 weight bytes"
        );
        let cpu_ref = encoder
            .forward_image(&rgb_variant, width, height)
            .expect("CPU reference on variant");
        let gpu_host = gpu_tensor.read_f32().expect("read warm ViT tensor");
        assert_parity(
            &gpu_host,
            &cpu_ref.0,
            "warm VisionEncoder::forward_tensor_gpu",
        );
    }
    let warm_avg_us = warm_total_us.div_euclid(WARM_REPEATS as u128);
    let legacy_submissions = VIT_NUM_LAYERS * (3 * VIT_NUM_HEADS + 4) + 2;
    eprintln!(
        "[L180.E ViT Telemetry] device={} layers={} heads={} patches={} submissions_per_call=1 (legacy={}) cold_upload_bytes={} warm_upload_bytes=0 cold_us={} warm_avg_us={}",
        device.name(),
        VIT_NUM_LAYERS,
        VIT_NUM_HEADS,
        VIT_GRID_SIDE * VIT_GRID_SIDE,
        legacy_submissions,
        enc_cold_bytes,
        cold_us,
        warm_avg_us
    );

    // 3. Drop device & registry while keeping `encoder` and `stem` alive: 0 strong VkDevice refs!
    drop(registry);
    drop(device);
    assert_eq!(
        weak_device.strong_count(),
        0,
        "CachedDeviceTensor / WeakDeviceWeightCache must NEVER retain strong Arc<dyn ComputeDevice>"
    );
    assert_eq!(encoder.blocks.len(), VIT_NUM_LAYERS);
    assert_eq!(stem.hidden_size, VIT_D_MODEL);
}

fn build_generic_qwen_vision_tower(vcfg: &VisionConfig) -> VisionTower {
    let h = vcfg.hidden_size;
    let pdim = vcfg.patch_dim();
    let inter = vcfg.intermediate_size;
    let merged_in = vcfg.merged_in_features();
    let out_h = vcfg.out_hidden_size;
    let patch_w = seeded_vec(h * pdim, SIN_PHASE_A, WEIGHT_SCALE_SMALL);
    let norm1_w = vec![1.0_f32; h];
    let q_w = seeded_vec(h * h, SIN_PHASE_B, WEIGHT_SCALE_SMALL);
    let k_w = seeded_vec(h * h, SIN_PHASE_C, WEIGHT_SCALE_SMALL);
    let v_w = seeded_vec(h * h, SIN_PHASE_D, WEIGHT_SCALE_SMALL);
    let o_w = seeded_vec(h * h, SIN_PHASE_A * 1.3, WEIGHT_SCALE_SMALL);
    let norm2_w = vec![1.0_f32; h];
    let fc1_w = seeded_vec(inter * h, SIN_PHASE_B * 1.3, WEIGHT_SCALE_SMALL);
    let fc2_w = seeded_vec(h * inter, SIN_PHASE_C * 1.3, WEIGHT_SCALE_SMALL);
    let m_norm_w = vec![1.0_f32; merged_in];
    let m_fc0_w = seeded_vec(inter * merged_in, SIN_PHASE_D * 1.3, WEIGHT_SCALE_SMALL);
    let m_fc2_w = seeded_vec(out_h * inter, SIN_PHASE_A * 1.7, WEIGHT_SCALE_SMALL);

    let dim_patch = [h, pdim];
    let dim_vec = [h];
    let dim_square = [h, h];
    let dim_up = [inter, h];
    let dim_down = [h, inter];
    let dim_merge_norm = [merged_in];
    let dim_merge_up = [inter, merged_in];
    let dim_merge_out = [out_h, inter];
    let qwen_st = build_f32_safetensors(&[
        ("visual.patch_embed.proj.weight", &dim_patch, &patch_w),
        ("visual.blocks.0.norm1.weight", &dim_vec, &norm1_w),
        ("visual.blocks.0.attn.q_proj.weight", &dim_square, &q_w),
        ("visual.blocks.0.attn.k_proj.weight", &dim_square, &k_w),
        ("visual.blocks.0.attn.v_proj.weight", &dim_square, &v_w),
        ("visual.blocks.0.attn.proj.weight", &dim_square, &o_w),
        ("visual.blocks.0.norm2.weight", &dim_vec, &norm2_w),
        ("visual.blocks.0.mlp.fc1.weight", &dim_up, &fc1_w),
        ("visual.blocks.0.mlp.fc2.weight", &dim_down, &fc2_w),
        ("visual.blocks.1.norm1.weight", &dim_vec, &norm1_w),
        ("visual.blocks.1.attn.q_proj.weight", &dim_square, &q_w),
        ("visual.blocks.1.attn.k_proj.weight", &dim_square, &k_w),
        ("visual.blocks.1.attn.v_proj.weight", &dim_square, &v_w),
        ("visual.blocks.1.attn.proj.weight", &dim_square, &o_w),
        ("visual.blocks.1.norm2.weight", &dim_vec, &norm2_w),
        ("visual.blocks.1.mlp.fc1.weight", &dim_up, &fc1_w),
        ("visual.blocks.1.mlp.fc2.weight", &dim_down, &fc2_w),
        ("visual.merger.ln_q.weight", &dim_merge_norm, &m_norm_w),
        ("visual.merger.mlp.0.weight", &dim_merge_up, &m_fc0_w),
        ("visual.merger.mlp.2.weight", &dim_merge_out, &m_fc2_w),
    ]);
    VisionTower::from_safetensors(&qwen_st, vcfg, &QwenNamer).expect("load VisionTower")
}

#[test]
fn test_vision_towers_checkpoint_and_generic_single_submit_zero_reupload() {
    let _guard = TELEMETRY_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(device) = acquire_vulkan_device() else {
        return;
    };
    let weak_device = Arc::downgrade(&device);
    let registry = KernelRegistry::new(Arc::clone(&device)).expect("compile KernelRegistry");

    let vcfg = VisionConfig::test_fixture();
    let pdim = vcfg.patch_dim();
    let generic_tower = build_generic_qwen_vision_tower(&vcfg);
    let coords = generate_grid_coords(
        CHECKPOINT_VIT_GRID_SIDE,
        CHECKPOINT_VIT_GRID_SIDE,
        vcfg.spatial_merge_size,
    )
    .expect("generate grid coords");
    let raw_patches = seeded_vec(coords.len() * pdim, SIN_PHASE_B, INPUT_SCALE_SMALL);
    let cpu_tower_out = generic_tower
        .forward_cpu(
            &raw_patches,
            CHECKPOINT_VIT_GRID_SIDE,
            CHECKPOINT_VIT_GRID_SIDE,
        )
        .expect("CPU generic VisionTower");

    reset_vit_gpu_telemetry();
    let gpu_tower_tensor = generic_tower
        .forward_tensor_gpu(
            &registry,
            &raw_patches,
            CHECKPOINT_VIT_GRID_SIDE,
            CHECKPOINT_VIT_GRID_SIDE,
        )
        .expect("cold generic VisionTower::forward_tensor_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    let tower_cold_bytes = vit_gpu_weight_upload_bytes_total();
    assert!(tower_cold_bytes > 0);
    let gpu_tower_host = gpu_tower_tensor
        .read_f32()
        .expect("read generic VisionTower tensor");
    assert_parity(
        &gpu_tower_host,
        &cpu_tower_out,
        "generic VisionTower::forward_tensor_gpu",
    );
    drop(gpu_tower_tensor);

    let gpu_tower_warm = generic_tower
        .forward_gpu(
            &registry,
            &raw_patches,
            CHECKPOINT_VIT_GRID_SIDE,
            CHECKPOINT_VIT_GRID_SIDE,
        )
        .expect("warm generic VisionTower::forward_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(vit_gpu_weight_upload_bytes_total(), tower_cold_bytes);
    assert_parity(
        &gpu_tower_warm,
        &cpu_tower_out,
        "generic VisionTower::forward_gpu",
    );

    // Part B: Checkpoint `multimodal_loader::VisionTower` (`d_vit = 128 -> num_heads = 2`)
    let ckpt_patch_dim = CHECKPOINT_VIT_PATCH_SIZE * CHECKPOINT_VIT_PATCH_SIZE * RGB_CHANNELS;
    let sw = |len: usize, ph: f32| seeded_vec(len, ph, WEIGHT_SCALE_SMALL);
    let ckpt_sq = sw(CHECKPOINT_D_VIT * CHECKPOINT_D_VIT, SIN_PHASE_C);
    let ckpt_norm = vec![1.0_f32; CHECKPOINT_D_VIT];
    let mut owned_entries: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "vision_tower.patch_embedder.input_proj.weight".to_owned(),
            vec![CHECKPOINT_D_VIT, ckpt_patch_dim],
            sw(CHECKPOINT_D_VIT * ckpt_patch_dim, SIN_PHASE_A),
        ),
        (
            "embed_vision.embedding_projection.weight".to_owned(),
            vec![LLM_HIDDEN_SIZE, CHECKPOINT_D_VIT],
            sw(LLM_HIDDEN_SIZE * CHECKPOINT_D_VIT, SIN_PHASE_B),
        ),
    ];
    for l in 0..CHECKPOINT_VIT_LAYERS {
        let p = format!("vision_tower.encoder.layers.{l}");
        for suffix in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.fc1",
            "mlp.fc2",
        ] {
            owned_entries.push((
                format!("{p}.{suffix}.weight"),
                vec![CHECKPOINT_D_VIT, CHECKPOINT_D_VIT],
                ckpt_sq.clone(),
            ));
        }
        for norm_name in ["input_layernorm", "post_attention_layernorm"] {
            owned_entries.push((
                format!("{p}.{norm_name}.weight"),
                vec![CHECKPOINT_D_VIT],
                ckpt_norm.clone(),
            ));
        }
    }
    let ckpt_refs: Vec<(&str, &[usize], &[f32])> = owned_entries
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let checkpoint_archive = build_f32_safetensors(&ckpt_refs);
    let (_proj, ckpt_tower) = load_checkpoint_vision_tower_if_present(
        &checkpoint_archive,
        LLM_HIDDEN_SIZE,
        QUANT_GROUP_SIZE,
    )
    .expect("load checkpoint VisionTower")
    .expect("checkpoint VisionTower present");

    let img_side = CHECKPOINT_VIT_GRID_SIDE * CHECKPOINT_VIT_PATCH_SIZE;
    let ckpt_rgb = seeded_vec(
        img_side * img_side * RGB_CHANNELS,
        SIN_PHASE_D,
        INPUT_SCALE_SMALL,
    );
    let cpu_ckpt = ckpt_tower
        .forward_cpu(&ckpt_rgb, img_side, img_side)
        .expect("CPU checkpoint VisionTower");

    reset_vit_gpu_telemetry();
    let gpu_ckpt_cold = ckpt_tower
        .forward_gpu(&registry, &ckpt_rgb, img_side, img_side)
        .expect("cold checkpoint VisionTower::forward_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    let ckpt_cold_bytes = vit_gpu_weight_upload_bytes_total();
    assert!(ckpt_cold_bytes > 0);
    assert_parity(
        &gpu_ckpt_cold,
        &cpu_ckpt,
        "checkpoint VisionTower::forward_gpu",
    );

    let gpu_ckpt_tensor = ckpt_tower
        .forward_tensor_gpu(&registry, &ckpt_rgb, img_side, img_side)
        .expect("warm checkpoint VisionTower::forward_tensor_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(vit_gpu_weight_upload_bytes_total(), ckpt_cold_bytes);
    let gpu_ckpt_host = gpu_ckpt_tensor
        .read_f32()
        .expect("read checkpoint VisionTower tensor");
    assert_parity(
        &gpu_ckpt_host,
        &cpu_ckpt,
        "checkpoint VisionTower::forward_tensor_gpu",
    );
    drop(gpu_ckpt_tensor);

    drop(registry);
    drop(device);
    assert_eq!(weak_device.strong_count(), 0);
    assert_eq!(generic_tower.blocks.len(), 2);
    assert_eq!(ckpt_tower.blocks.len(), CHECKPOINT_VIT_LAYERS);
}

fn build_seeded_audio_encoder() -> AudioEncoder {
    let sw = |len: usize, ph: f32| seeded_vec(len, ph, WEIGHT_SCALE_SMALL);
    let sq = AUDIO_D_MODEL * AUDIO_D_MODEL;
    let conv1 = AudioConv1dLayer {
        in_channels: AUDIO_N_MELS,
        out_channels: AUDIO_D_MODEL,
        kernel_size: AUDIO_CONV_KERNEL,
        stride: AUDIO_CONV1_STRIDE,
        padding: AUDIO_CONV_PADDING,
        weights: sw(
            AUDIO_D_MODEL * AUDIO_N_MELS * AUDIO_CONV_KERNEL,
            SIN_PHASE_A,
        ),
        bias: sw(AUDIO_D_MODEL, SIN_PHASE_B),
    };
    let conv2 = AudioConv1dLayer {
        in_channels: AUDIO_D_MODEL,
        out_channels: AUDIO_D_MODEL,
        kernel_size: AUDIO_CONV_KERNEL,
        stride: AUDIO_CONV2_STRIDE,
        padding: AUDIO_CONV_PADDING,
        weights: sw(sq * AUDIO_CONV_KERNEL, SIN_PHASE_C),
        bias: sw(AUDIO_D_MODEL, SIN_PHASE_D),
    };
    let layers: Vec<AudioTransformerLayer> = (0..AUDIO_NUM_LAYERS)
        .map(|layer_idx| {
            let s = f32::from(u8::try_from(layer_idx).expect("fits u8")) * 0.04;
            AudioTransformerLayer::new_multi_head(MultiHeadAudioLayerConfig {
                d_model: AUDIO_D_MODEL,
                num_heads: AUDIO_NUM_HEADS,
                q_proj: sw(sq, SIN_PHASE_A + s),
                k_proj: sw(sq, SIN_PHASE_B + s),
                v_proj: sw(sq, SIN_PHASE_C + s),
                o_proj: sw(sq, SIN_PHASE_D + s),
                ffn_weights: sw(sq, SIN_PHASE_A * 1.4 + s),
                conformer_depthwise_conv: Some(sw(
                    AUDIO_D_MODEL * AUDIO_CONFORMER_KERNEL,
                    SIN_PHASE_B * 1.4 + s,
                )),
            })
        })
        .collect();
    let projector = AudioEncoderProjector::new(
        AUDIO_D_MODEL,
        LLM_HIDDEN_SIZE,
        1,
        1,
        sw(LLM_HIDDEN_SIZE * AUDIO_D_MODEL, SIN_PHASE_C),
        Some(sw(LLM_HIDDEN_SIZE, SIN_PHASE_D)),
    )
    .expect("build AudioEncoderProjector");
    AudioEncoder {
        conv1,
        conv2,
        layers,
        projector,
    }
}

fn build_checkpoint_audio_tower() -> flm_model::loader::multimodal_loader::AudioTower {
    let sw = |len: usize, ph: f32| seeded_vec(len, ph, WEIGHT_SCALE_SMALL);
    let sq_w = sw(AUDIO_D_MODEL * AUDIO_D_MODEL, SIN_PHASE_C);
    let dw_w = sw(AUDIO_D_MODEL * AUDIO_CONFORMER_KERNEL, SIN_PHASE_D);
    let mut audio_entries: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "audio_tower.subsample_conv_projection.layer0.conv.weight".to_owned(),
            vec![AUDIO_D_MODEL, AUDIO_N_MELS, AUDIO_CONV_KERNEL],
            sw(
                AUDIO_D_MODEL * AUDIO_N_MELS * AUDIO_CONV_KERNEL,
                SIN_PHASE_A,
            ),
        ),
        (
            "audio_tower.subsample_conv_projection.layer1.conv.weight".to_owned(),
            vec![AUDIO_D_MODEL, AUDIO_D_MODEL, AUDIO_CONV_KERNEL],
            sw(
                AUDIO_D_MODEL * AUDIO_D_MODEL * AUDIO_CONV_KERNEL,
                SIN_PHASE_B,
            ),
        ),
        (
            "audio_tower.subsample_conv_projection.input_proj_linear.weight".to_owned(),
            vec![AUDIO_D_MODEL, AUDIO_D_MODEL],
            sw(AUDIO_D_MODEL * AUDIO_D_MODEL, SIN_PHASE_C),
        ),
        (
            "audio_tower.output_proj.weight".to_owned(),
            vec![AUDIO_PROJ_DIM, AUDIO_D_MODEL],
            sw(AUDIO_PROJ_DIM * AUDIO_D_MODEL, SIN_PHASE_D),
        ),
        (
            "audio_tower.output_proj.bias".to_owned(),
            vec![AUDIO_PROJ_DIM],
            sw(AUDIO_PROJ_DIM, SIN_PHASE_A),
        ),
        (
            "embed_audio.embedding_projection.weight".to_owned(),
            vec![LLM_HIDDEN_SIZE, AUDIO_PROJ_DIM],
            sw(LLM_HIDDEN_SIZE * AUDIO_PROJ_DIM, SIN_PHASE_B),
        ),
    ];
    for l in 0..AUDIO_NUM_LAYERS {
        let p = format!("audio_tower.layers.{l}");
        for suffix in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "feed_forward1.ffw_layer_1",
        ] {
            audio_entries.push((
                format!("{p}.{suffix}.weight"),
                vec![AUDIO_D_MODEL, AUDIO_D_MODEL],
                sq_w.clone(),
            ));
        }
        audio_entries.push((
            format!("{p}.lconv1d.depthwise_conv1d.weight"),
            vec![AUDIO_D_MODEL, AUDIO_CONFORMER_KERNEL],
            dw_w.clone(),
        ));
    }
    let audio_refs: Vec<(&str, &[usize], &[f32])> = audio_entries
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let audio_st = build_f32_safetensors(&audio_refs);
    let (_ckpt_enc, ckpt_audio_tower) =
        load_checkpoint_audio_tower_if_present(&audio_st, LLM_HIDDEN_SIZE, QUANT_GROUP_SIZE)
            .expect("load checkpoint AudioTower")
            .expect("checkpoint AudioTower present");
    ckpt_audio_tower
}

#[test]
fn test_audio_encoder_and_checkpoint_audio_tower_single_submit_zero_reupload() {
    let _guard = TELEMETRY_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(device) = acquire_vulkan_device() else {
        return;
    };
    let weak_device = Arc::downgrade(&device);
    let registry = KernelRegistry::new(Arc::clone(&device)).expect("compile KernelRegistry");
    let audio_encoder = build_seeded_audio_encoder();

    let mel = seeded_vec(
        AUDIO_MEL_FRAMES * AUDIO_N_MELS,
        SIN_PHASE_A,
        INPUT_SCALE_SMALL,
    );
    let (cpu_audio, cpu_toks) = audio_encoder
        .forward_mel(&mel, AUDIO_MEL_FRAMES)
        .expect("CPU AudioEncoder::forward_mel");

    reset_audio_gpu_telemetry();
    let t_cold = Instant::now();
    let (gpu_audio_cold, gpu_toks_cold) = audio_encoder
        .forward_mel_gpu(&registry, &mel, AUDIO_MEL_FRAMES)
        .expect("cold AudioEncoder::forward_mel_gpu");
    let cold_us = t_cold.elapsed().as_micros();
    assert_eq!(gpu_toks_cold, cpu_toks);
    assert_eq!(
        audio_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(audio_gpu_submissions_total(), EXPECTED_SUBMISSIONS_PER_CALL);
    let audio_cold_bytes = audio_gpu_weight_upload_bytes_total();
    assert!(
        audio_cold_bytes > 0,
        "cold AudioEncoder must upload weights once"
    );
    assert_parity(&gpu_audio_cold, &cpu_audio, "AudioEncoder::forward_mel_gpu");

    let mut warm_us_sum = 0_u128;
    for iter in 0..WARM_REPEATS {
        let mel_variant = seeded_vec(
            AUDIO_MEL_FRAMES * AUDIO_N_MELS,
            SIN_PHASE_B + f32::from(u8::try_from(iter).expect("fits u8")) * 0.06,
            INPUT_SCALE_SMALL,
        );
        let t_warm = Instant::now();
        let (gpu_tensor_opt, warm_toks) = audio_encoder
            .forward_mel_tensor_gpu(&registry, &mel_variant, AUDIO_MEL_FRAMES)
            .expect("warm AudioEncoder::forward_mel_tensor_gpu");
        warm_us_sum += t_warm.elapsed().as_micros();
        assert_eq!(warm_toks, cpu_toks);
        assert_eq!(
            audio_gpu_submissions_last_call(),
            EXPECTED_SUBMISSIONS_PER_CALL
        );
        assert_eq!(
            audio_gpu_weight_upload_bytes_total(),
            audio_cold_bytes,
            "warm AudioEncoder call #{iter} must upload 0 weight bytes"
        );
        let (cpu_var, _) = audio_encoder
            .forward_mel(&mel_variant, AUDIO_MEL_FRAMES)
            .expect("CPU AudioEncoder variant");
        let gpu_host = gpu_tensor_opt
            .expect("non-zero audio token tensor")
            .read_f32()
            .expect("read warm AudioEncoder tensor");
        assert_parity(
            &gpu_host,
            &cpu_var,
            "warm AudioEncoder::forward_mel_tensor_gpu",
        );
    }
    eprintln!(
        "[L180.E Audio Telemetry] device={} layers={} heads={} mel_frames={} submissions_per_call=1 cold_upload_bytes={} warm_upload_bytes=0 cold_us={} warm_avg_us={}",
        device.name(),
        AUDIO_NUM_LAYERS,
        AUDIO_NUM_HEADS,
        AUDIO_MEL_FRAMES,
        audio_cold_bytes,
        cold_us,
        warm_us_sum.div_euclid(WARM_REPEATS as u128)
    );

    let ckpt_audio_tower = build_checkpoint_audio_tower();

    let (cpu_tower_audio, cpu_tower_frames) = ckpt_audio_tower
        .forward_cpu(&mel, AUDIO_MEL_FRAMES)
        .expect("CPU checkpoint AudioTower");

    reset_audio_gpu_telemetry();
    let (gpu_tower_cold, gpu_tower_frames) = ckpt_audio_tower
        .forward_gpu(&registry, &mel, AUDIO_MEL_FRAMES)
        .expect("cold checkpoint AudioTower::forward_gpu");
    assert_eq!(gpu_tower_frames, cpu_tower_frames);
    assert_eq!(
        audio_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    let tower_cold_bytes = audio_gpu_weight_upload_bytes_total();
    assert!(tower_cold_bytes > 0);
    assert_parity(
        &gpu_tower_cold,
        &cpu_tower_audio,
        "checkpoint AudioTower::forward_gpu",
    );

    let (gpu_tower_tensor, gpu_tensor_frames) = ckpt_audio_tower
        .forward_tensor_gpu(&registry, &mel, AUDIO_MEL_FRAMES)
        .expect("warm checkpoint AudioTower::forward_tensor_gpu");
    assert_eq!(gpu_tensor_frames, cpu_tower_frames);
    assert_eq!(
        audio_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    assert_eq!(audio_gpu_weight_upload_bytes_total(), tower_cold_bytes);
    let gpu_tower_host = gpu_tower_tensor
        .read_f32()
        .expect("read checkpoint AudioTower tensor");
    assert_parity(
        &gpu_tower_host,
        &cpu_tower_audio,
        "checkpoint AudioTower::forward_tensor_gpu",
    );
    drop(gpu_tower_tensor);

    drop(registry);
    drop(device);
    assert_eq!(weak_device.strong_count(), 0);
    assert_eq!(audio_encoder.layers.len(), AUDIO_NUM_LAYERS);
    assert_eq!(ckpt_audio_tower.layers.len(), AUDIO_NUM_LAYERS);
}

const SWIGLU_TOWER_LAYERS: usize = 4;
const SWIGLU_TOWER_HEADS: usize = 16;
const SWIGLU_TOWER_HEAD_DIM: usize = 8;
const SWIGLU_TOWER_HIDDEN: usize = SWIGLU_TOWER_HEADS * SWIGLU_TOWER_HEAD_DIM;
const SWIGLU_TOWER_INTER: usize = 192;
const SWIGLU_TOWER_PATCH: usize = 4;
const SWIGLU_TOWER_GRID: usize = 4;
const SWIGLU_IO_ALLOCS_PER_CALL: usize = 2;
const BYTES_PER_F32_U64: u64 = 4;

#[derive(Debug)]
struct AllocCountingDevice {
    inner: Arc<dyn ComputeDevice>,
    alloc_calls: AtomicUsize,
    alloc_bytes: AtomicU64,
}

impl AllocCountingDevice {
    fn reset_counters(&self) {
        self.alloc_calls.store(0, Ordering::SeqCst);
        self.alloc_bytes.store(0, Ordering::SeqCst);
    }
}

impl ComputeDevice for AllocCountingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }
    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }
    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_calls.fetch_add(1, Ordering::SeqCst);
        self.alloc_bytes
            .fetch_add(desc.size_bytes, Ordering::SeqCst);
        self.inner.alloc(desc)
    }
    fn alloc_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_calls.fetch_add(1, Ordering::SeqCst);
        self.alloc_bytes
            .fetch_add(desc.size_bytes, Ordering::SeqCst);
        self.inner.alloc_init(desc, data)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }
    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

fn build_four_block_16head_swiglu_tower(vcfg: &VisionConfig) -> VisionTower {
    let h = vcfg.hidden_size;
    let pdim = vcfg.patch_dim();
    let inter = vcfg.intermediate_size;
    let merged_in = vcfg.merged_in_features();
    let out_h = vcfg.out_hidden_size;
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "visual.patch_embed.proj.weight".to_owned(),
            vec![h, pdim],
            seeded_vec(h * pdim, SIN_PHASE_A, WEIGHT_SCALE_SMALL),
        ),
        (
            "visual.merger.ln_q.weight".to_owned(),
            vec![merged_in],
            vec![1.0_f32; merged_in],
        ),
        (
            "visual.merger.mlp.0.weight".to_owned(),
            vec![inter, merged_in],
            seeded_vec(inter * merged_in, SIN_PHASE_C, WEIGHT_SCALE_SMALL),
        ),
        (
            "visual.merger.mlp.2.weight".to_owned(),
            vec![out_h, inter],
            seeded_vec(out_h * inter, SIN_PHASE_D, WEIGHT_SCALE_SMALL),
        ),
    ];
    for l in 0..vcfg.num_hidden_layers {
        let phase_shift = f32::from(u8::try_from(l).expect("fits u8")) * 0.071 + 0.03;
        let norm1: Vec<f32> = (0..h)
            .map(|i| 0.9 + f32::from(u8::try_from((i + l) % 17).expect("u8")) * 0.01)
            .collect();
        let norm2: Vec<f32> = (0..h)
            .map(|i| 0.95 + f32::from(u8::try_from((i + l * 3) % 13).expect("u8")) * 0.01)
            .collect();
        entries.push((format!("visual.blocks.{l}.norm1.weight"), vec![h], norm1));
        entries.push((format!("visual.blocks.{l}.norm2.weight"), vec![h], norm2));
        for (k_idx, name) in ["q_proj", "k_proj", "v_proj", "proj"]
            .into_iter()
            .enumerate()
        {
            let ph = SIN_PHASE_A + phase_shift + f32::from(u8::try_from(k_idx).expect("u8")) * 0.05;
            entries.push((
                format!("visual.blocks.{l}.attn.{name}.weight"),
                vec![h, h],
                seeded_vec(h * h, ph, WEIGHT_SCALE_SMALL),
            ));
        }
        entries.push((
            format!("visual.blocks.{l}.mlp.gate_proj.weight"),
            vec![inter, h],
            seeded_vec(inter * h, SIN_PHASE_B + phase_shift, WEIGHT_SCALE_SMALL),
        ));
        entries.push((
            format!("visual.blocks.{l}.mlp.up_proj.weight"),
            vec![inter, h],
            seeded_vec(inter * h, SIN_PHASE_C + phase_shift, WEIGHT_SCALE_SMALL),
        ));
        entries.push((
            format!("visual.blocks.{l}.mlp.down_proj.weight"),
            vec![h, inter],
            seeded_vec(h * inter, SIN_PHASE_D + phase_shift, WEIGHT_SCALE_SMALL),
        ));
    }
    let refs: Vec<(&str, &[usize], &[f32])> = entries
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let st = build_f32_safetensors(&refs);
    VisionTower::from_safetensors(&st, vcfg, &QwenNamer).expect("load 4-block 16-head SwiGLU tower")
}

#[test]
fn test_four_block_16head_swiglu_vision_tower_zero_warm_weight_allocs_and_uploads() {
    let _guard = TELEMETRY_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(raw_device) = acquire_vulkan_device() else {
        return;
    };
    let counting = Arc::new(AllocCountingDevice {
        inner: raw_device,
        alloc_calls: AtomicUsize::new(0),
        alloc_bytes: AtomicU64::new(0),
    });
    let counting_cloned = Arc::clone(&counting);
    let device: Arc<dyn ComputeDevice> = counting_cloned;
    let weak_device = Arc::downgrade(&device);
    let registry = KernelRegistry::new(Arc::clone(&device)).expect("compile KernelRegistry");

    let vcfg = VisionConfig {
        patch_size: SWIGLU_TOWER_PATCH,
        spatial_merge_size: VIT_MERGE_SIZE,
        temporal_patch_size: 1,
        in_channels: RGB_CHANNELS,
        hidden_size: SWIGLU_TOWER_HIDDEN,
        intermediate_size: SWIGLU_TOWER_INTER,
        num_hidden_layers: SWIGLU_TOWER_LAYERS,
        num_attention_heads: SWIGLU_TOWER_HEADS,
        head_dim: SWIGLU_TOWER_HEAD_DIM,
        window_size: Some(VIT_WINDOW_SIZE),
        act_fn: VisionActFn::Swiglu,
        merger_reduce: PixelUnshuffleReduce::None,
        out_hidden_size: LLM_HIDDEN_SIZE,
    };
    let tower = build_four_block_16head_swiglu_tower(&vcfg);
    assert_eq!(tower.blocks.len(), SWIGLU_TOWER_LAYERS);

    let num_patches = SWIGLU_TOWER_GRID * SWIGLU_TOWER_GRID;
    let patch_elems = num_patches * vcfg.patch_dim();
    let raw_cold = seeded_vec(patch_elems, SIN_PHASE_A, INPUT_SCALE_SMALL);
    let cpu_cold = tower
        .forward_cpu(&raw_cold, SWIGLU_TOWER_GRID, SWIGLU_TOWER_GRID)
        .expect("CPU 4-block 16-head SwiGLU VisionTower");
    let expected_io_bytes =
        ((patch_elems + cpu_cold.len()) as u64).saturating_mul(BYTES_PER_F32_U64);

    reset_vit_gpu_telemetry();
    counting.reset_counters();
    let gpu_cold_t = tower
        .forward_tensor_gpu(&registry, &raw_cold, SWIGLU_TOWER_GRID, SWIGLU_TOWER_GRID)
        .expect("cold 4-block 16-head SwiGLU forward_tensor_gpu");
    assert_eq!(
        vit_gpu_submissions_last_call(),
        EXPECTED_SUBMISSIONS_PER_CALL
    );
    let cold_upload_bytes = vit_gpu_weight_upload_bytes_total();
    assert!(cold_upload_bytes > 0, "cold pass must upload weights");
    assert!(counting.alloc_calls.load(Ordering::SeqCst) > SWIGLU_IO_ALLOCS_PER_CALL);
    let gpu_cold = gpu_cold_t.read_f32().expect("read cold SwiGLU output");
    assert_parity(&gpu_cold, &cpu_cold, "cold 4-block 16-head SwiGLU tower");
    drop(gpu_cold_t);

    for warm_idx in 1..=2usize {
        let phase = SIN_PHASE_B + f32::from(u8::try_from(warm_idx).expect("u8")) * 0.09;
        let raw_warm = seeded_vec(patch_elems, phase, INPUT_SCALE_SMALL);
        let cpu_warm = tower
            .forward_cpu(&raw_warm, SWIGLU_TOWER_GRID, SWIGLU_TOWER_GRID)
            .expect("CPU warm reference");
        counting.reset_counters();
        let gpu_warm_t = tower
            .forward_tensor_gpu(&registry, &raw_warm, SWIGLU_TOWER_GRID, SWIGLU_TOWER_GRID)
            .expect("warm 4-block 16-head SwiGLU forward_tensor_gpu");
        assert_eq!(
            vit_gpu_submissions_last_call(),
            EXPECTED_SUBMISSIONS_PER_CALL
        );
        assert_eq!(
            vit_gpu_weight_upload_bytes_total(),
            cold_upload_bytes,
            "warm pass #{warm_idx} must upload strictly 0 B of weights (no LINEAR_CACHE eviction)"
        );
        let warm_allocs = counting.alloc_calls.load(Ordering::SeqCst);
        let warm_bytes = counting.alloc_bytes.load(Ordering::SeqCst);
        assert_eq!(
            warm_allocs, SWIGLU_IO_ALLOCS_PER_CALL,
            "warm pass #{warm_idx} must allocate 0 weight/scratch buffers (only input+output tensors)"
        );
        assert_eq!(
            warm_bytes, expected_io_bytes,
            "warm pass #{warm_idx} allocated bytes ({warm_bytes}) must equal exact I/O tensor bytes ({expected_io_bytes})"
        );
        let gpu_warm = gpu_warm_t.read_f32().expect("read warm SwiGLU output");
        assert_parity(&gpu_warm, &cpu_warm, "warm 4-block 16-head SwiGLU tower");
        drop(gpu_warm_t);
    }

    drop(registry);
    drop(counting);
    drop(device);
    assert_eq!(weak_device.strong_count(), 0);
}
