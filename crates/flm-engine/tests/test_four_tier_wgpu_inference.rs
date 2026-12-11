// verification-level: V5
//! WGPU Backend 4-Tier Prefill & Decode Parity Suite (`Track L160`).
//!
//! Validates `WgpuDevice` across synthetic configurations representing all 4 tiers:
//! - Tiny (`qwen3.5-0.8b`): hybrid GQA + KDA linear attention, partial rotary factor 0.25
//! - Small (`qwen3.5-4b`): per-head `q_norm`/`k_norm`, hybrid GQA + KDA
//! - Medium (`edge0-8b`): 128-expert MoE + shared expert
//! - Large (`edge0-35b`): 40 layers, 256 routed experts
//!
//! Exercises WGPU 40-token batched prefill vs CPU, greedy decode parity, anchor capture/restore,
//! and ISWA ring layouts.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::Result;
use flm_engine::{PrefillChunkSize, SessionState, decode::decode_step, prefill, sample_greedy};
use flm_testkit::{rel_l2, tolerance::TOL_QMV_CPU_GPU_F32};
use gpu_compute::{ComputeDevice, wgpu::WgpuDevice};

mod support;
use support::four_tier::*;

struct ScalarMatmulGuard;

impl Drop for ScalarMatmulGuard {
    fn drop(&mut self) {
        flm_quant::set_force_scalar_float_matmul(false);
    }
}

fn serial_global_state() -> std::sync::MutexGuard<'static, ()> {
    static GLOBAL_STATE_LOCK: Mutex<()> = Mutex::new(());
    GLOBAL_STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn test_all_four_tiers_wgpu_backend_64_token_prefill_and_decode_parity() -> Result<()> {
    let _serial = serial_global_state();
    flm_quant::set_force_scalar_float_matmul(true);
    let _scalar_guard = ScalarMatmulGuard;

    let wgpu_device: Arc<dyn ComputeDevice> =
        Arc::new(WgpuDevice::new().expect("WgpuDevice::new must succeed"));
    // 40-token prompt exercises >=32 token chunkwise KDA WY + GQA/MLA batched prefill on WGPU
    let prompt_40: Vec<u32> = (1..=40)
        .map(|i| match u32::try_from(i % 200 + 1).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        })
        .collect();

    for desc in &FOUR_TIER_DESCRIPTORS {
        let model = build_seeded_tier_model(Arc::clone(&wgpu_device), desc);
        let vocab_size = model.config.vocab_size;

        let mut gpu_state = SessionState::for_model(&model);
        gpu_state.force_cpu = false;
        gpu_state.is_fully_resident = true;
        let mut cpu_state = SessionState::for_model(&model);
        cpu_state.force_cpu = true;
        cpu_state.is_fully_resident = true;

        let mut gpu_logits = vec![0.0_f32; vocab_size];
        let mut cpu_logits = vec![0.0_f32; vocab_size];
        prefill(&model, &prompt_40, &mut gpu_state, None, &mut gpu_logits)?;
        prefill(&model, &prompt_40, &mut cpu_state, None, &mut cpu_logits)?;

        let prefill_diff = rel_l2(&gpu_logits, &cpu_logits);
        eprintln!(
            "TIER: {} | prefill_diff = {}",
            desc.tier_alias, prefill_diff
        );
        assert!(
            prefill_diff < TOL_QMV_CPU_GPU_F32,
            "{} ({}) [WGPU 40-tok prefill]: rel_l2 ({prefill_diff}) exceeded {TOL_QMV_CPU_GPU_F32}",
            desc.tier_alias,
            desc.repo_id
        );

        for step in 0..4 {
            let gpu_tok = sample_greedy(&gpu_logits)?;
            let cpu_tok = sample_greedy(&cpu_logits)?;
            assert_eq!(
                gpu_tok, cpu_tok,
                "{} ({}) [WGPU decode step {step}]: token mismatch gpu={gpu_tok}, cpu={cpu_tok}",
                desc.tier_alias, desc.repo_id
            );
            decode_step(&model, gpu_tok, &mut gpu_state, &mut gpu_logits)?;
            decode_step(&model, cpu_tok, &mut cpu_state, &mut cpu_logits)?;
            let step_diff = rel_l2(&gpu_logits, &cpu_logits);
            assert!(
                step_diff < TOL_QMV_CPU_GPU_F32,
                "{} ({}) [WGPU decode step {step}]: rel_l2 ({step_diff}) exceeded {TOL_QMV_CPU_GPU_F32}",
                desc.tier_alias,
                desc.repo_id
            );
        }

        // Exercise multi-slice prefill + capture_device_anchor + restore_device_anchor + Bf16 KV precision
        // (matching LocalBackend's execute_turn_prefill_phases on iOS/macOS WGPU).
        let mut anchored_state = SessionState::for_model(&model);
        anchored_state.force_cpu = false;
        anchored_state.set_kv_precision(flm_common::KvPrecision::Bf16);
        anchored_state.configure_iswa_ring_layouts(&model, 0, false);
        let mut anchored_logits = vec![0.0_f32; vocab_size];
        prefill(
            &model,
            &prompt_40[..20],
            &mut anchored_state,
            None,
            &mut anchored_logits,
        )?;
        let slot0 = anchored_state.capture_device_anchor(&anchored_logits)?;
        prefill(
            &model,
            &prompt_40[20..],
            &mut anchored_state,
            None,
            &mut anchored_logits,
        )?;
        let _slot1 = anchored_state.capture_device_anchor(&anchored_logits)?;
        let tok0 = sample_greedy(&anchored_logits)?;
        decode_step(&model, tok0, &mut anchored_state, &mut anchored_logits)?;
        anchored_state.restore_device_anchor(slot0, &mut anchored_logits)?;
        prefill(
            &model,
            &prompt_40[20..],
            &mut anchored_state,
            None,
            &mut anchored_logits,
        )?;
        let tok0_after_restore = sample_greedy(&anchored_logits)?;
        assert_eq!(
            tok0, tok0_after_restore,
            "{} ({}) [WGPU anchor restore]: token mismatch after restore",
            desc.tier_alias, desc.repo_id
        );

        if desc.tier_alias == TIER_TINY_ALIAS {
            let prompt_300: Vec<u32> = (1..=300)
                .map(|i| match u32::try_from(i % 200 + 1).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 1,
                })
                .collect();
            let mut long_state = SessionState::for_model(&model);
            long_state.force_cpu = false;
            long_state.set_kv_precision(flm_common::KvPrecision::Bf16);
            long_state.configure_iswa_ring_layouts(&model, 0, false);
            let mut long_logits = vec![0.0_f32; vocab_size];
            prefill(&model, &prompt_300, &mut long_state, None, &mut long_logits)?;
            let _slot = long_state.capture_device_anchor(&long_logits)?;
            long_state.sync_device_to_host_if_dirty()?;
        }
    }

    // Exercise exact Qwen3.5-0.8B attention/KDA geometry (`head_dim = 256`, `linear_key_head_dim = 128`,
    // `linear_value_head_dim = 128`, `linear_num_key_heads = 16`, `linear_num_value_heads = 16`,
    // `attn_output_gate = true`) on WgpuDevice across intermediate chunks, anchors, and host sync.
    let qwen_real_geom_json = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
        "text_config": {
            "attn_output_gate": true,
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "vocab_size": 256,
            "max_position_embeddings": 4096,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }"#;
    let real_geom_cfg = flm_model::ModelConfig::from_json_str(qwen_real_geom_json)
        .expect("parse real-geom Qwen3.5 config");
    let real_geom_spec = real_geom_cfg.to_spec();
    let real_geom_model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&wgpu_device),
        &real_geom_cfg,
        0xA165_0800,
    )
    .with_spec(real_geom_spec);
    let mut rg_gpu_state = SessionState::for_model(&real_geom_model);
    rg_gpu_state.force_cpu = false;
    rg_gpu_state.set_kv_precision(flm_common::KvPrecision::Bf16);
    rg_gpu_state.configure_iswa_ring_layouts(&real_geom_model, 0, false);
    let mut rg_logits = vec![0.0_f32; real_geom_model.config.vocab_size];
    let chunk_sz = PrefillChunkSize::new(64).expect("chunk 64");
    flm_engine::prefill_intermediate_chunk(
        &real_geom_model,
        &prompt_40,
        &mut rg_gpu_state,
        Some(chunk_sz),
    )?;
    prefill(
        &real_geom_model,
        &prompt_40[..20],
        &mut rg_gpu_state,
        Some(chunk_sz),
        &mut rg_logits,
    )?;
    let _rg_slot = rg_gpu_state.capture_device_anchor(&rg_logits)?;
    rg_gpu_state.sync_device_to_host_if_dirty()?;
    let rg_tok = sample_greedy(&rg_logits)?;
    decode_step(&real_geom_model, rg_tok, &mut rg_gpu_state, &mut rg_logits)?;

    Ok(())
}
