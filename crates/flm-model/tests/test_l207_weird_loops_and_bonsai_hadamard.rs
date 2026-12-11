// verification-level: V5
//! End-to-end V5 behavioral & CPU/GPU parity integration suite for Track L207.C:
//! 1. `Looped-Qwen4-35B-A3B` Open-Channel Pure-Recurrence Loop Adapter (`v3` `sushi_compat`,
//!    `v4` `mlx` `delta_rms_match`, `alesha_v3` `T=1..8`, `LoopCD-Hidden`, per-pass isolated
//!    GDN/QSA states, zero-rank `LoRA` skip, and `StrataSession` prefill/decode/reset parity).
//! 2. Generic Multi-Pass Looped Core (`SenseNova-Loop-9B` + `MhcConfig` Sinkhorn mixing,
//!    `varloop` / `Ouro` / `Huginn` early exit, and arbitrary nested/asymmetric loop schedules
//!    with per-logical-slot state isolation + atomic rollback).
//! 3. `Ternary-Bonsai-2.5-27B` (`prism.hadamard.*` v1/v2 metadata, normalized Sylvester FWHT
//!    `block_size = 512 / 1024` + explicit signs, `Q2_0` [42] / `PQ2_0` [142] / `PTQ1_0` [143] /
//!    `Q1_0` [41] codecs, strict legacy group-128 type-42 rejection, and CPU vs live Vulkan GPU
//!    parity `< 1e-4`).

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Error, Result, Shape};
use flm_model::{
    arch::inkling::SenseNovaLoopConfig,
    modules::looped_core::{
        GenericLoopRuntimeGates, GenericLoopedSchedule, LoopGateKind, LoopSegment,
        SenseNovaMhcMixer, VarloopExitConfig, VarloopExitGateWeights,
    },
    strata::{
        CrossPassMixerStep, LoopAdapterActivation, LoopAdapterManifest, LoopAdapterScratch,
        LoopCdRef, LoopCdRmsMode, MixerSource, SHatMode, StrataExpertFormat, StrataLoopAdapter,
        StrataModel, StrataModelOpenOptions, SyntheticStrataOptions, WorkspaceEntryStep,
        apply_hc_cross_pass_mixer, apply_hc_workspace_entry, apply_loop_cd_hidden,
        build_synthetic_strata_byte_sources,
        session::{StrataEngine, StrataLoadOptions},
    },
};
use flm_ops::{
    GpuTensor,
    kernels::bonsai::{
        BonsaiKernelFormat, BonsaiQmvBindings, HadamardRotateBindings, HadamardRotateSpec,
        bonsai_dequant_cpu, bonsai_dequant_gpu, bonsai_qmv_cpu, bonsai_qmv_gpu,
        compile_bonsai_dequant_kernel, compile_bonsai_qmv_kernel, compile_hadamard_rotate_kernel,
        hadamard_rotate_cpu, hadamard_rotate_gpu, pack_bonsai_weight_bytes_to_u32,
    },
};
use flm_quant::{
    bonsai_ternary::{
        PQ2_0_BLOCK_BYTES, PQ2_0_BLOCK_ELEMS, dequant_q2_0_row, quantize_matrix_pq2_0_ternary,
        quantize_matrix_ptq1_0, quantize_matrix_q2_0_ternary,
    },
    convert::f32_to_bf16_bits,
    gguf_blocks::dequantize_gguf_row,
    hadamard_prism::{
        META_PRISM_HADAMARD_AXIS, META_PRISM_HADAMARD_BLOCK_SIZE,
        META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, META_PRISM_HADAMARD_SIGN_MODE,
        META_PRISM_HADAMARD_SIGN_VALUES, META_PRISM_HADAMARD_SIGN_WIDTHS,
        META_PRISM_HADAMARD_TIED_OUTPUT, META_PRISM_HADAMARD_TRANSFORM,
        META_PRISM_HADAMARD_VERSION, META_PRISM_HADAMARD_WEIGHT_NAMES, PRISM_AXIS_INPUT_LAST_DIM,
        PRISM_SIGN_MODE_EXPLICIT, PRISM_TRANSFORM_NORMALIZED_SYLVESTER, PrismHadamardMetadata,
        PrismRotationDirection, prism_rotate_input_row_inplace, prism_unrotate_inverse_row_inplace,
    },
};
use flm_safetensors::{
    DeclaredTensor, GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType,
    SafeTensorsWriter, build_gguf_v3_bytes, gguf::validate_q2_0_tensor_byte_len,
};
use serde_json::json;

const GPU_CPU_PARITY_TOL: f32 = 1.0e-4;
const ROTATED_ORTHOGONALITY_TOL: f32 = 1.0e-3;
const STRATA_PREFILL_DECODE_TOL: f32 = 1.0e-3;

fn idx_f32(idx: usize) -> f32 {
    match u16::try_from(idx % 65_521) {
        Ok(v) => f32::from(v),
        Err(_overflow) => 0.0,
    }
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

struct StEntry {
    name: String,
    dtype: DType,
    shape: Shape,
    bytes: Vec<u8>,
}

fn encode_safetensors(entries: &[StEntry]) -> Result<Vec<u8>> {
    let mut decls = Vec::with_capacity(entries.len());
    for e in entries {
        decls.push(DeclaredTensor::new(e.name.clone(), e.dtype, e.shape)?);
    }
    let mut writer = SafeTensorsWriter::new(Vec::new(), decls, BTreeMap::new())?;
    for e in entries {
        writer.write_tensor(&e.name, &e.bytes)?;
    }
    let (bytes, receipt) = writer.finish_into_inner()?;
    assert_eq!(receipt.tensor_offsets.len(), entries.len());
    Ok(bytes)
}

fn synth_loop_adapter_safetensors(
    manifest: &LoopAdapterManifest,
    rank: usize,
    include_tanh_keys: bool,
    include_zero_lora: bool,
    seed: usize,
) -> Result<Vec<u8>> {
    let hc = manifest.hc_count;
    let h = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    let mut entries: Vec<StEntry> = Vec::new();
    let mut push_t = |name: String, dtype: DType, shape: Shape, bytes: Vec<u8>| {
        entries.push(StEntry {
            name,
            dtype,
            shape,
            bytes,
        });
    };

    let make_vec = |len: usize, salt: usize, amp: f32| -> Vec<f32> {
        (0..len)
            .map(|i| (idx_f32(i + salt + seed) * 0.173).sin() * amp)
            .collect()
    };

    let ones = vec![1.0_f32; hcd];
    push_t(
        "workspace_entry.norm_a.weight".to_owned(),
        DType::F32,
        Shape::from([hc, h]),
        f32_le_bytes(&ones),
    );
    push_t(
        "workspace_entry.norm_s.weight".to_owned(),
        DType::F32,
        Shape::from([hc, h]),
        f32_le_bytes(&ones),
    );
    push_t(
        "workspace_entry.entry_a_t".to_owned(),
        DType::BF16,
        Shape::from([hcd * 2, rank]),
        bf16_le_bytes(&make_vec(hcd * 2 * rank, 13, 0.06)),
    );
    push_t(
        "workspace_entry.entry_b_t".to_owned(),
        DType::BF16,
        Shape::from([rank, hcd]),
        bf16_le_bytes(&make_vec(rank * hcd, 29, 0.06)),
    );

    let trained = manifest
        .max_trained_passes
        .unwrap_or(manifest.num_passes)
        .min(manifest.num_passes);
    for p in 1..trained {
        let gs = make_vec(hcd, 41 + p * 7, 0.18);
        let gm_raw = make_vec(hcd, 59 + p * 11, 0.35);
        let gm_tanh: Vec<f32> = gm_raw.iter().map(|&v| v.tanh()).collect();
        push_t(
            format!("pass.{p}.workspace_entry.gs_tanh"),
            DType::F32,
            Shape::from([hc, h]),
            f32_le_bytes(&gs),
        );
        let gm_store = if manifest.sushi_compat && manifest.delta_rms_match {
            &gm_tanh
        } else {
            &gm_raw
        };
        push_t(
            format!("pass.{p}.workspace_entry.gm"),
            DType::F32,
            Shape::from([hc, h]),
            f32_le_bytes(gm_store),
        );
        if include_tanh_keys {
            push_t(
                format!("pass.{p}.workspace_entry.gm_tanh"),
                DType::F32,
                Shape::from([hc, h]),
                f32_le_bytes(&gm_tanh),
            );
        }
    }

    for &layer in &manifest.mixer_layers {
        push_t(
            format!("mixer.{layer}.norm.weight"),
            DType::F32,
            Shape::from([hc, h]),
            f32_le_bytes(&ones),
        );
        push_t(
            format!("mixer.{layer}.mix_a_t"),
            DType::BF16,
            Shape::from([hcd, rank]),
            bf16_le_bytes(&make_vec(hcd * rank, 71 + layer * 3, 0.05)),
        );
        push_t(
            format!("mixer.{layer}.mix_b_t"),
            DType::BF16,
            Shape::from([rank, hcd]),
            bf16_le_bytes(&make_vec(rank * hcd, 83 + layer * 5, 0.05)),
        );
        for p in 1..trained {
            let gam_raw = make_vec(hcd, 97 + layer + p * 13, 0.25);
            let gam_tanh: Vec<f32> = gam_raw.iter().map(|&v| v.tanh()).collect();
            let dkap = make_vec(hcd, 113 + layer + p * 17, 0.15);
            let opd_raw: Vec<f32> = dkap.iter().map(|&v| 1.0 + v).collect();
            let opd_tanh: Vec<f32> = dkap.iter().map(|&v| 1.0 + v.tanh()).collect();
            let gam_store = if manifest.sushi_compat && manifest.delta_rms_match {
                &gam_tanh
            } else {
                &gam_raw
            };
            let opd_store = if manifest.sushi_compat && manifest.delta_rms_match {
                &opd_tanh
            } else {
                &opd_raw
            };
            push_t(
                format!("pass.{p}.mixer.{layer}.gamma"),
                DType::F32,
                Shape::from([hc, h]),
                f32_le_bytes(gam_store),
            );
            push_t(
                format!("pass.{p}.mixer.{layer}.one_plus_dkappa"),
                DType::F32,
                Shape::from([hc, h]),
                f32_le_bytes(opd_store),
            );
            if include_tanh_keys {
                push_t(
                    format!("pass.{p}.mixer.{layer}.gamma_tanh"),
                    DType::F32,
                    Shape::from([hc, h]),
                    f32_le_bytes(&gam_tanh),
                );
                push_t(
                    format!("pass.{p}.mixer.{layer}.one_plus_dkappa_tanh"),
                    DType::F32,
                    Shape::from([hc, h]),
                    f32_le_bytes(&opd_tanh),
                );
            }
        }
    }

    if include_zero_lora {
        push_t(
            "gate.2.lora_a".to_owned(),
            DType::F32,
            Shape::from([4, h]),
            f32_le_bytes(&vec![0.0_f32; 4 * h]),
        );
        push_t(
            "gate.2.lora_b".to_owned(),
            DType::F32,
            Shape::from([h, 4]),
            f32_le_bytes(&vec![0.0_f32; h * 4]),
        );
    }

    encode_safetensors(&entries)
}

fn make_loop_test_manifest(
    num_passes: usize,
    delta_rms_match: bool,
    sushi_compat: bool,
    omega: f32,
) -> LoopAdapterManifest {
    LoopAdapterManifest {
        format: "mlx_serve_looped_qwen4_exp_v1".to_owned(),
        source_ckpt: Some("ckpt_best.safetensors".to_owned()),
        source_schema: Some("looped_qwen4_exp_v1".to_owned()),
        sha256: None,
        num_passes,
        core_start: 1,
        core_end: 3,
        hc_count: 4,
        hidden_size: 64,
        mixer_layers: vec![2],
        mixer_source: MixerSource::CoreExit,
        s_hat_mode: SHatMode::RmsMatch,
        delta_rms_match,
        sushi_compat,
        strip_zero_loras: true,
        max_trained_passes: Some(3),
        coda_lora_layers: 0,
        gate_lora_rank: 16,
        coda_gate_lora_rank: 0,
        loop_cd_omega: omega,
        loop_cd_ref: LoopCdRef::First,
        loop_cd_rms_mode: LoopCdRmsMode::PerStream,
        loop_cd_rms_match: true,
        has_dflash_bridges: false,
        dtype: Some("bfloat16".to_owned()),
        tensor_count: None,
        activation: LoopAdapterActivation::Silu,
    }
}

fn verify_strata_loop_session_and_alesha_t5(
    ad_alesha: StrataLoopAdapter,
    ad_v4: StrataLoopAdapter,
) -> Result<()> {
    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 2077,
        nvfp4_ple: false,
    })?;
    let mut profile = flm_common::policy::DeviceProfile::default();
    profile.memory.total_ram_bytes = 2 << 30;
    profile.memory.available_budget_bytes = 1 << 30;
    let open_opts = StrataModelOpenOptions {
        device_profile: profile.clone(),
        requested_context_len: 128,
        explicit_memory_budget_bytes: Some(512 << 20),
        ..StrataModelOpenOptions::default()
    };
    let model =
        StrataModel::from_byte_sources(sources.clone(), open_opts)?.with_loop_adapter(ad_alesha)?;
    let vocab = model.geometry().n_vocab;
    let prompt = [4u32, 9, 15];

    let mut st_prefill = model.new_session_state()?;
    let mut ls_prefill = model
        .new_loop_session_state()
        .ok_or_else(|| Error::Config("missing loop state for prefill".to_owned()))?;
    assert_eq!(ls_prefill.extra_pass_count(), 4);
    let mut logits_prefill = vec![0.0_f32; vocab];
    model.prefill_tokens_with_loop_state(
        &mut st_prefill,
        &mut ls_prefill,
        &prompt,
        &mut logits_prefill,
        None,
    )?;

    let mut st_dec = model.new_session_state()?;
    let mut ls_dec = model
        .new_loop_session_state()
        .ok_or_else(|| Error::Config("missing loop state for decode".to_owned()))?;
    let mut logits_dec = vec![0.0_f32; vocab];
    for &tok in &prompt {
        model.decode_token_with_loop_state(&mut st_dec, &mut ls_dec, tok, &mut logits_dec, None)?;
    }
    let pd_err = logits_prefill
        .iter()
        .zip(logits_dec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pd_err < STRATA_PREFILL_DECODE_TOL,
        "alesha T=5 prefill vs decode drift: {pd_err}"
    );

    let p0 = ls_dec
        .core_gdn_state(&st_dec, 0, 0)
        .ok_or_else(|| Error::Config("missing pass 0 core GDN state".to_owned()))?;
    for pass in 1..5 {
        let pe = ls_dec
            .core_gdn_state(&st_dec, pass, 0)
            .ok_or_else(|| Error::Config("missing extra pass core GDN state".to_owned()))?;
        let diff = p0
            .iter()
            .zip(pe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff > 1.0e-5,
            "pass {pass} GDN state collided with pass 0 (diff={diff})"
        );
    }

    let engine = StrataEngine::from_byte_sources(
        sources,
        StrataLoadOptions {
            max_context_len: 128,
            memory_budget_bytes: Some(512 << 20),
            device_profile: Some(profile),
            ..StrataLoadOptions::default()
        },
    )?;
    engine.model().attach_loop_adapter(ad_v4)?;
    let mut session = engine.new_session()?;
    let run1 = session.prefill(&prompt)?.to_vec();
    session.reset();
    let run2 = session.prefill(&prompt)?.to_vec();
    assert_eq!(
        run1, run2,
        "StrataSession::reset() must reset all isolated loop pass states deterministically"
    );
    Ok(())
}

#[test]
fn test_l207_strata_open_channel_loop_adapter_v3_v4_alesha_and_session_parity() -> Result<()> {
    let m_v4 = make_loop_test_manifest(3, true, false, 0.3);
    let m_sushi = make_loop_test_manifest(3, true, true, 0.3);
    let m_v3 = make_loop_test_manifest(3, false, false, 0.3);
    let m_alesha_t5 = make_loop_test_manifest(5, true, false, 0.25);

    let b_v4 = synth_loop_adapter_safetensors(&m_v4, 8, true, true, 9)?;
    let b_sushi = synth_loop_adapter_safetensors(&m_sushi, 8, false, true, 9)?;
    let b_v3 = synth_loop_adapter_safetensors(&m_v3, 8, false, false, 9)?;
    let b_alesha = synth_loop_adapter_safetensors(&m_alesha_t5, 8, true, false, 9)?;

    let ad_v4 = StrataLoopAdapter::from_safetensors_bytes(m_v4, &b_v4)?;
    let ad_sushi = StrataLoopAdapter::from_safetensors_bytes(m_sushi, &b_sushi)?;
    let ad_v3 = StrataLoopAdapter::from_safetensors_bytes(m_v3, &b_v3)?;
    let ad_alesha = StrataLoopAdapter::from_safetensors_bytes(m_alesha_t5, &b_alesha)?;

    assert_eq!(ad_v4.active_lora_count(), 0);
    assert_eq!(ad_sushi.active_lora_count(), 0);

    let hcd = ad_v4.manifest.hc_dim();
    let anchor: Vec<f32> = (0..hcd).map(|i| (idx_f32(i) * 0.11).sin() * 2.0).collect();
    let prev_exit: Vec<f32> = (0..hcd).map(|i| (idx_f32(i) * 0.17).cos() * 1.4).collect();
    let mut sc = LoopAdapterScratch::new(hcd, ad_v4.max_rank());
    let mut out_v4 = vec![0.0_f32; hcd];
    let mut out_sushi = vec![0.0_f32; hcd];
    let mut out_v3 = vec![0.0_f32; hcd];

    let entry_step = WorkspaceEntryStep {
        anchor: &anchor,
        prev_exit: &prev_exit,
        pass_idx: 1,
        rms_eps: 1.0e-6,
    };
    apply_hc_workspace_entry(
        entry_step,
        &ad_v4.workspace_entry,
        &ad_v4.manifest,
        &mut sc,
        &mut out_v4,
    )?;
    apply_hc_workspace_entry(
        entry_step,
        &ad_sushi.workspace_entry,
        &ad_sushi.manifest,
        &mut sc,
        &mut out_sushi,
    )?;
    apply_hc_workspace_entry(
        entry_step,
        &ad_v3.workspace_entry,
        &ad_v3.manifest,
        &mut sc,
        &mut out_v3,
    )?;

    let v4_vs_sushi = out_v4
        .iter()
        .zip(out_sushi.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(v4_vs_sushi < 1.0e-6, "sushi vs v4 drift: {v4_vs_sushi}");

    let v4_vs_v3 = out_v4
        .iter()
        .zip(out_v3.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        v4_vs_v3 > 1.0e-3,
        "delta_rms_match had no effect: {v4_vs_v3}"
    );

    let mut mix_v4 = out_v4.clone();
    apply_hc_cross_pass_mixer(
        &mut mix_v4,
        CrossPassMixerStep {
            core_exit: &prev_exit,
            pass_idx: 2,
            rms_eps: 1.0e-6,
        },
        ad_v4.mixer_for_layer(2).expect("mixer 2"),
        &ad_v4.manifest,
        &mut sc,
    )?;
    let mix_diff = mix_v4
        .iter()
        .zip(out_v4.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(mix_diff > 1.0e-3, "HCCrossPassMixer had no effect");

    let mut cd_vec = mix_v4.clone();
    apply_loop_cd_hidden(&mut cd_vec, &anchor, &ad_v4.manifest)?;
    let cd_diff = cd_vec
        .iter()
        .zip(mix_v4.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(cd_diff > 1.0e-3, "LoopCD-Hidden had no effect");

    verify_strata_loop_session_and_alesha_t5(ad_alesha, ad_v4)
}

#[test]
fn test_l207_generic_loop_sensenova_varloop_ouro_huginn_and_nested_rollback() -> Result<()> {
    // 1. SenseNova-Loop-9B exact 56-logical-layer schedule + Sinkhorn-Knopp MhcConfig.
    let sn_json = json!({
        "model_type": "sensenova_loop",
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "text_config": {
            "model_type": "sensenova_loop_text",
            "hidden_size": 3584,
            "num_hidden_layers": 32,
            "vocab_size": 248_320,
            "max_position_embeddings": 524_288,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 10240,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "rms_norm_eps": 1e-6
        },
        "loop_settings": {
            "start": 4,
            "end": 28,
            "eval_count": 2,
            "counts": [1, 2, 3]
        },
        "mhc": {
            "start": 0,
            "end": 32,
            "streams": 4,
            "iterations": 20,
            "pre_scale": 1.0,
            "fixed_identity": false
        }
    });
    let sn_cfg = SenseNovaLoopConfig::from_config_json(&sn_json)
        .map_err(|err| Error::Config(err.to_string()))?;
    let sn_sched = GenericLoopedSchedule::from_sensenova_config(&sn_cfg)?;
    assert_eq!(sn_sched.max_logical_layer_count(), 56);
    let mhc_cfg = sn_cfg.mhc.expect("mhc");
    let mixer = SenseNovaMhcMixer::from_logits(
        mhc_cfg,
        vec![0.25; 4],
        vec![0.5; 4],
        &[
            0.3, -0.2, 0.4, 0.1, -0.4, 0.7, 0.2, -0.1, 0.2, 0.1, 0.5, -0.3, -0.1, 0.3, -0.2, 0.6,
        ],
    )?;
    for r in 0..4 {
        let sum: f32 = (0..4).map(|c| mixer.h_res()[r * 4 + c]).sum();
        assert!((sum - 1.0).abs() < 1.0e-4);
    }
    let mut sn_state = sn_sched.new_state(8, 4, 2);
    let mut sn_hidden = vec![0.25_f32, 0.5, 0.75, 1.0, 0.2, 0.4, 0.6, 0.8];
    let missing_mhc = sn_sched.execute_token(
        &mut sn_hidden,
        &mut sn_state,
        &GenericLoopRuntimeGates::default(),
        |_step, _h, _slot| Ok(()),
    );
    assert!(
        matches!(missing_mhc, Err(Error::Config(_))),
        "MhcSinkhorn without mhc_mixer must fail loudly with Error::Config"
    );
    let sn_before = sn_hidden.clone();
    let sn_rep = sn_sched.execute_token(
        &mut sn_hidden,
        &mut sn_state,
        &GenericLoopRuntimeGates {
            mhc_mixer: Some(&mixer),
            ..GenericLoopRuntimeGates::default()
        },
        |step, h, slot| {
            slot.append_kv(h, h)?;
            slot.recurrent_state[0] += idx_f32(step.logical_slot) + 1.0;
            Ok(())
        },
    )?;
    assert_eq!(sn_rep.executed_logical_slots.len(), 56);
    let mhc_delta = sn_hidden
        .iter()
        .zip(&sn_before)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        mhc_delta > 0.05,
        "MhcSinkhorn execute_token must apply Sinkhorn mixing (delta={mhc_delta})"
    );

    // 2. Variable-depth early exit (Ouro / Huginn) enforcing min_passes..=max_passes budget.
    let exit_cfg = VarloopExitConfig {
        min_passes: 2,
        max_passes: 5,
        halt_epsilon: 0.02,
        rms_norm_eps: 1.0e-6,
        accumulate_weighted_hidden: true,
    };
    let var_sched = GenericLoopedSchedule::from_varloop(6, 1, 5, exit_cfg)?;
    let fast_exit = VarloopExitGateWeights::new(vec![5.0; 8], 4.0, None)?;
    let mut var_state = var_sched.new_state(8, 2, 0);
    let mut h_var = vec![1.0_f32; 8];
    let var_rep = var_sched.execute_token(
        &mut h_var,
        &mut var_state,
        &GenericLoopRuntimeGates {
            varloop_exit: Some(&fast_exit),
            ..GenericLoopRuntimeGates::default()
        },
        |_step, h, slot| {
            slot.append_kv(h, h)?;
            Ok(())
        },
    )?;
    assert_eq!(var_rep.varloop_traces[0].executed_passes, 2);
    assert!(var_rep.varloop_traces[0].exited_early);
    assert_eq!(var_state.slot(9)?.kv_tokens, 0);
    assert_eq!(var_state.slot(21)?.kv_tokens, 1);

    // 3. Asymmetric nested schedule + atomic rollback.
    let nested = GenericLoopedSchedule::from_asymmetric_segments(
        6,
        vec![LoopSegment::with_nested(
            1,
            5,
            2,
            LoopGateKind::None,
            vec![LoopSegment::flat(2, 4, 2, LoopGateKind::None)],
        )],
    )?;
    // 1 prelude + 2 * (1 + 4 + 1) + 1 coda = 14 slots.
    assert_eq!(nested.max_logical_layer_count(), 14);
    let mut n_state = nested.new_state(4, 4, 2);
    let mut h_n = vec![0.5_f32; 4];
    let rep_first = nested.execute_token(
        &mut h_n,
        &mut n_state,
        &GenericLoopRuntimeGates::default(),
        |step, h, slot| {
            slot.append_kv(h, h)?;
            slot.recurrent_state[0] = idx_f32(step.logical_slot) + 1.0;
            Ok(())
        },
    )?;
    assert_eq!(rep_first.executed_logical_slots.len(), 14);
    let snap = n_state.capture_snapshot();
    let rep_second = nested.execute_token(
        &mut h_n,
        &mut n_state,
        &GenericLoopRuntimeGates::default(),
        |_step, h, slot| {
            slot.append_kv(h, h)?;
            slot.recurrent_state[0] += 50.0;
            Ok(())
        },
    )?;
    assert_eq!(rep_second.executed_logical_slots.len(), 14);
    assert_eq!(n_state.position(), 2);
    n_state.rollback_to(&snap)?;
    assert_eq!(n_state.position(), 1);
    for slot_idx in 0..14 {
        assert_eq!(n_state.slot(slot_idx)?.kv_tokens, 1);
        assert!(
            (n_state.slot(slot_idx)?.recurrent_state[0] - (idx_f32(slot_idx) + 1.0)).abs() < 1.0e-6
        );
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
fn verify_bonsai_and_hadamard_1024_gpu(
    store: &GgufMappedStore,
    x: &[f32],
    x_rot_ref: &[f32],
    sign_diag: &[f32],
    out_rows: usize,
    in_dim: usize,
    block_size: usize,
) -> Result<()> {
    let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
        flm_testkit::warn_no_gpu();
        return Ok(());
    };
    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk_ctx);

    let k_fwd = compile_hadamard_rotate_kernel(
        dev.as_ref(),
        HadamardRotateSpec {
            block_size,
            has_signs: true,
            direction: PrismRotationDirection::ForwardInput,
        },
    )?;
    let k_inv = compile_hadamard_rotate_kernel(
        dev.as_ref(),
        HadamardRotateSpec {
            block_size,
            has_signs: true,
            direction: PrismRotationDirection::InverseOutput,
        },
    )?;

    let d_x = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([in_dim]), x)?;
    let d_signs = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([in_dim]), sign_diag)?;
    let d_x_rot = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([in_dim]))?;
    let d_x_inv = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([in_dim]))?;

    hadamard_rotate_gpu(
        dev.as_ref(),
        k_fwd.as_ref(),
        HadamardRotateBindings {
            in_x: &d_x,
            in_signs: Some(&d_signs),
            out_y: &d_x_rot,
        },
        1,
        in_dim,
        block_size,
    )?;
    let gpu_rotated_x = d_x_rot.read_f32()?;
    let mut cpu_rotated_x = vec![0.0_f32; in_dim];
    hadamard_rotate_cpu(
        x,
        1,
        in_dim,
        block_size,
        Some(sign_diag),
        PrismRotationDirection::ForwardInput,
        &mut cpu_rotated_x,
    )?;
    let fwd_err = gpu_rotated_x
        .iter()
        .zip(cpu_rotated_x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        fwd_err < GPU_CPU_PARITY_TOL,
        "hadamard_rotate_gpu forward 1024 drift: {fwd_err}"
    );

    hadamard_rotate_gpu(
        dev.as_ref(),
        k_inv.as_ref(),
        HadamardRotateBindings {
            in_x: &d_x_rot,
            in_signs: Some(&d_signs),
            out_y: &d_x_inv,
        },
        1,
        in_dim,
        block_size,
    )?;
    let gpu_unrotated_x = d_x_inv.read_f32()?;
    let inv_err = gpu_unrotated_x
        .iter()
        .zip(x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        inv_err < GPU_CPU_PARITY_TOL,
        "hadamard_rotate_gpu inverse 1024 roundtrip drift: {inv_err}"
    );

    for (fmt, tensor_name) in [
        (BonsaiKernelFormat::Q2_0, "blk.0.attn_q.weight"),
        (BonsaiKernelFormat::Pq2_0, "blk.0.attn_k.weight"),
        (BonsaiKernelFormat::Ptq1_0, "blk.0.attn_v.weight"),
    ] {
        let raw = store.tensor_bytes(tensor_name)?;
        let mut host_qmv = vec![0.0_f32; out_rows];
        bonsai_qmv_cpu(fmt, raw, x_rot_ref, &mut host_qmv)?;
        let mut host_deq = vec![0.0_f32; out_rows * in_dim];
        bonsai_dequant_cpu(fmt, raw, out_rows, in_dim, &mut host_deq)?;

        let words = pack_bonsai_weight_bytes_to_u32(raw);
        let d_w = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([words.len()]), &words)?;
        let d_y = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_rows]))?;
        let d_deq = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_rows * in_dim]))?;

        let k_qmv = compile_bonsai_qmv_kernel(dev.as_ref(), fmt)?;
        let k_deq = compile_bonsai_dequant_kernel(dev.as_ref(), fmt)?;
        bonsai_qmv_gpu(
            dev.as_ref(),
            k_qmv.as_ref(),
            fmt,
            BonsaiQmvBindings {
                in_weights_words: &d_w,
                in_x: &d_x_rot,
                out_y: &d_y,
            },
            out_rows,
            in_dim,
        )?;
        bonsai_dequant_gpu(
            dev.as_ref(),
            k_deq.as_ref(),
            fmt,
            &d_w,
            &d_deq,
            out_rows,
            in_dim,
        )?;

        let dev_qmv = d_y.read_f32()?;
        let dev_deq = d_deq.read_f32()?;
        let qmv_err = host_qmv
            .iter()
            .zip(dev_qmv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let deq_err = host_deq
            .iter()
            .zip(dev_deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            qmv_err < GPU_CPU_PARITY_TOL,
            "bonsai_qmv_gpu {fmt:?} drift: {qmv_err}"
        );
        assert!(
            deq_err < GPU_CPU_PARITY_TOL,
            "bonsai_dequant_gpu {fmt:?} drift: {deq_err}"
        );
    }
    Ok(())
}

#[test]
fn test_l207_bonsai_ternary_q2_0_pq2_0_ptq1_0_and_hadamard_1024_cpu_gpu_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();

    let block_size = 1024usize;
    let in_dim = 1024usize;
    let out_rows = 8usize;
    let header_signs: Vec<i32> = (0..in_dim)
        .map(|i| if (i * 13 + 7) % 3 == 0 { -1 } else { 1 })
        .collect();
    let sign_diag: Vec<f32> = header_signs
        .iter()
        .map(|&s| if s < 0 { -1.0_f32 } else { 1.0_f32 })
        .collect();

    let mut dense_w = Vec::with_capacity(out_rows * in_dim);
    for r in 0..out_rows {
        for c in 0..in_dim {
            dense_w.push(match (r * 7 + c * 3) % 3 {
                0 => -0.5_f32,
                1 => 0.0_f32,
                _ => 0.5_f32,
            });
        }
    }
    let mut rotated_w = dense_w;
    for row in rotated_w.chunks_exact_mut(in_dim) {
        prism_rotate_input_row_inplace(row, block_size, Some(&sign_diag))?;
    }

    let q2_group64_bytes = quantize_matrix_q2_0_ternary(&rotated_w, out_rows, in_dim)?;
    let prism_group128_bytes = quantize_matrix_pq2_0_ternary(&rotated_w, out_rows, in_dim)?;
    let ternary_ptq1_bytes = quantize_matrix_ptq1_0(&rotated_w, out_rows, in_dim)?;

    let metadata = [
        (META_PRISM_HADAMARD_VERSION, GgufMetadataValue::U32(2)),
        (
            META_PRISM_HADAMARD_TIED_OUTPUT,
            GgufMetadataValue::Bool(true),
        ),
        (META_PRISM_HADAMARD_BLOCK_SIZE, GgufMetadataValue::U32(1024)),
        (
            META_PRISM_HADAMARD_TRANSFORM,
            GgufMetadataValue::String(PRISM_TRANSFORM_NORMALIZED_SYLVESTER.to_owned()),
        ),
        (
            META_PRISM_HADAMARD_AXIS,
            GgufMetadataValue::String(PRISM_AXIS_INPUT_LAST_DIM.to_owned()),
        ),
        (
            META_PRISM_HADAMARD_SIGN_MODE,
            GgufMetadataValue::String(PRISM_SIGN_MODE_EXPLICIT.to_owned()),
        ),
        (
            META_PRISM_HADAMARD_WEIGHT_NAMES,
            GgufMetadataValue::StringArray(vec![
                "blk.0.attn_q.weight".to_owned(),
                "blk.0.attn_k.weight".to_owned(),
                "blk.0.attn_v.weight".to_owned(),
            ]),
        ),
        (
            META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES,
            GgufMetadataValue::StringArray(vec!["token_embd.weight".to_owned()]),
        ),
        (
            META_PRISM_HADAMARD_SIGN_WIDTHS,
            GgufMetadataValue::I32Array(vec![1024]),
        ),
        (
            META_PRISM_HADAMARD_SIGN_VALUES,
            GgufMetadataValue::I32Array(header_signs),
        ),
    ];
    let dims = [1024u64, 8u64];
    let gguf_bytes = build_gguf_v3_bytes(
        &metadata,
        &[
            (
                "blk.0.attn_q.weight",
                &dims,
                GgufTensorType::Q2_0,
                &q2_group64_bytes,
            ),
            (
                "blk.0.attn_k.weight",
                &dims,
                GgufTensorType::Pq2_0,
                &prism_group128_bytes,
            ),
            (
                "blk.0.attn_v.weight",
                &dims,
                GgufTensorType::Ptq1_0,
                &ternary_ptq1_bytes,
            ),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    let store = GgufMappedStore::from_vec(gguf_bytes)?;
    let prism =
        PrismHadamardMetadata::from_gguf_store(&store)?.expect("prism.hadamard.* metadata parsed");
    assert_eq!(prism.version, 2);
    assert!(prism.tied_output);
    assert_eq!(prism.block_size, 1024);
    assert!(prism.requires_input_rotation("blk.0.attn_q.weight"));
    assert!(prism.requires_inverse_output_rotation("token_embd.weight"));

    let legacy_err = validate_q2_0_tensor_byte_len(PQ2_0_BLOCK_ELEMS, PQ2_0_BLOCK_BYTES)
        .expect_err("legacy group-128 type-42 must be rejected");
    assert!(legacy_err.to_string().contains("legacy group-128"));
    let mut dummy_out = vec![0.0_f32; PQ2_0_BLOCK_ELEMS];
    let row_err = dequant_q2_0_row(&vec![0u8; PQ2_0_BLOCK_BYTES], &mut dummy_out)
        .expect_err("dequant_q2_0_row must reject legacy group-128 size");
    assert!(row_err.to_string().contains("legacy group-128"));

    let x: Vec<f32> = (0..in_dim)
        .map(|i| (idx_f32(i) * 0.21).cos() * 1.3)
        .collect();
    let mut host_x_rot = x.clone();
    prism.rotate_input_row_inplace(&mut host_x_rot)?;

    let mut x_roundtrip = host_x_rot.clone();
    prism.unrotate_inverse_row_inplace(&mut x_roundtrip)?;
    let rt_err = x
        .iter()
        .zip(x_roundtrip.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        rt_err < GPU_CPU_PARITY_TOL,
        "FWHT-1024 roundtrip err: {rt_err}"
    );

    let mut x_wrong_order = x.clone();
    prism_unrotate_inverse_row_inplace(&mut x_wrong_order, block_size, Some(&sign_diag))?;
    let order_diff = host_x_rot
        .iter()
        .zip(x_wrong_order.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        order_diff > 0.1,
        "forward vs inverse Hadamard sign order unexpectedly collapsed"
    );

    let q2_stored = store.tensor_bytes("blk.0.attn_q.weight")?;
    let mut y_q2_host = vec![0.0_f32; out_rows];
    bonsai_qmv_cpu(
        BonsaiKernelFormat::Q2_0,
        q2_stored,
        &host_x_rot,
        &mut y_q2_host,
    )?;

    let mut deq_q2_rot = vec![0.0_f32; out_rows * in_dim];
    dequantize_gguf_row(GgufTensorType::Q2_0, q2_stored, &mut deq_q2_rot)?;
    for (r, row) in deq_q2_rot.chunks_exact_mut(in_dim).enumerate() {
        prism.unrotate_inverse_row_inplace(row)?;
        let expected_dot: f32 = row.iter().zip(x.iter()).map(|(w, xv)| w * xv).sum();
        assert!(
            (expected_dot - y_q2_host[r]).abs() < ROTATED_ORTHOGONALITY_TOL,
            "rotated Q2_0 row {r} mismatch: {expected_dot} vs {}",
            y_q2_host[r]
        );
    }

    #[cfg(feature = "vulkan")]
    verify_bonsai_and_hadamard_1024_gpu(
        &store,
        &x,
        &host_x_rot,
        &sign_diag,
        out_rows,
        in_dim,
        block_size,
    )?;
    Ok(())
}

/// Optional real-checkpoint verification enabled when `FLM_L207_REAL_ASSETS_DIR` points to
/// downloaded `Looped-Qwen4-35B-A3B` (`sushi/default_t3`, `mlx/default_t3`) and
/// `Ternary-Bonsai-2-2B-Q2_0.gguf` assets.
#[test]
fn test_l207_optional_real_hf_assets_load_and_parity() -> Result<()> {
    const ENV_ASSETS_DIR: &str = "FLM_L207_REAL_ASSETS_DIR";
    let Some(root_os) = std::env::var_os(ENV_ASSETS_DIR) else {
        return Ok(());
    };
    let root = std::path::PathBuf::from(root_os);

    // 1. Load real `sushi/default_t3` (36 keys, folded) and `mlx/default_t3` (54 keys, v4 *_tanh).
    let sushi_dir = root.join("looped_qwen4/sushi/default_t3");
    let mlx_dir = root.join("looped_qwen4/mlx/default_t3");
    let ad_sushi = StrataLoopAdapter::load_from_files(
        &sushi_dir.join("loop_adapter_mlx.json"),
        &sushi_dir.join("loop_adapter_mlx.safetensors"),
    )?;
    let ad_mlx = StrataLoopAdapter::load_from_files(
        &mlx_dir.join("loop_adapter_mlx.json"),
        &mlx_dir.join("loop_adapter_mlx.safetensors"),
    )?;
    assert_eq!(ad_sushi.manifest.num_passes, 3);
    assert_eq!(ad_mlx.manifest.num_passes, 3);
    assert_eq!(ad_sushi.manifest.core_start, 12);
    assert_eq!(ad_sushi.manifest.core_end, 28);
    assert_eq!(ad_sushi.manifest.mixer_layers, vec![15, 19, 23, 27]);
    assert_eq!(ad_sushi.active_lora_count(), 0);
    assert_eq!(ad_mlx.active_lora_count(), 0);
    assert_eq!(
        ad_sushi.workspace_entry.pass_gates,
        ad_mlx.workspace_entry.pass_gates
    );
    for &l in &[15usize, 19, 23, 27] {
        assert_eq!(
            ad_sushi.mixer_for_layer(l).expect("sushi mixer").pass_gates,
            ad_mlx.mixer_for_layer(l).expect("mlx mixer").pass_gates
        );
    }

    verify_real_bonsai_2_2b_gguf(&root)
}

fn verify_real_bonsai_2_2b_gguf(root: &std::path::Path) -> Result<()> {
    // 2. Open real `Ternary-Bonsai-2-2B-Q2_0.gguf` (546 MB), validate compact BonsaiTernary load!
    let bonsai_path = root.join("bonsai2_2b/Ternary-Bonsai-2-2B-Q2_0.gguf");
    let store = Arc::new(GgufMappedStore::open(&bonsai_path)?);
    let prism = PrismHadamardMetadata::from_gguf_store(&store)?
        .ok_or_else(|| Error::Config("real Bonsai GGUF must carry prism.hadamard.*".to_owned()))?;
    assert_eq!(prism.version, 2);
    assert!(prism.tied_output);
    assert_eq!(prism.block_size, 512);
    assert_eq!(prism.sign_widths, vec![2048, 6144]);
    assert!(prism.requires_input_rotation("blk.0.attn_gate.weight"));
    assert!(prism.requires_inverse_output_rotation("token_embd.weight"));

    // Load FULL real model on CPU and verify compact RepackedTiles::BonsaiTernary eliminates
    // the 5-6x Affine8 RAM blowup (~546 MB compact vs ~2.7 GB Affine8!).
    let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model =
        flm_model::loader::load_model_from_gguf_store(cpu_dev, &store, None, Some(&bonsai_path))?;
    let Some(flm_model::modules::linear::RepackedTiles::BonsaiTernary(emb_mat)) =
        model.word_embeddings.repacked_tile_4x8()
    else {
        return Err(Error::Tensor(
            "real token_embd.weight must load as compact RepackedTiles::BonsaiTernary".to_owned(),
        ));
    };
    assert!(emb_mat.is_zero_copy_mapped());
    assert_eq!(emb_mat.host_heap_bytes(), 0);
    assert!(emb_mat.is_inverse);
    let emb_bytes = emb_mat.resident_weight_bytes();
    assert!(
        emb_bytes < 160 * 1024 * 1024,
        "token_embd.weight must remain ~143 MB compact Q2_0, got {emb_bytes} B"
    );
    let mut total_model_weight_bytes = model.word_embeddings.resident_weight_bytes();
    for layer in &model.layers {
        total_model_weight_bytes += match &layer.attention {
            flm_model::AttentionModule::Gqa(g) => {
                g.q_proj.resident_weight_bytes()
                    + g.k_proj.resident_weight_bytes()
                    + g.v_proj.resident_weight_bytes()
                    + g.o_proj.resident_weight_bytes()
            }
            flm_model::AttentionModule::Kda(k) => {
                k.q_proj.resident_weight_bytes()
                    + k.k_proj.resident_weight_bytes()
                    + k.v_proj.resident_weight_bytes()
                    + k.f_proj.resident_weight_bytes()
                    + k.b_proj.resident_weight_bytes()
                    + k.g_proj.resident_weight_bytes()
                    + k.o_proj.resident_weight_bytes()
            }
            _ => 0,
        };
        if let flm_model::MlpModule::Dense(d) = &layer.mlp {
            total_model_weight_bytes += d.gate_proj.resident_weight_bytes()
                + d.up_proj.resident_weight_bytes()
                + d.down_proj.resident_weight_bytes();
        }
    }
    assert!(
        total_model_weight_bytes < 750 * 1024 * 1024,
        "real Ternary-Bonsai-2-2B must stay compact (<750 MiB vs ~2.7 GiB Affine8), got {total_model_weight_bytes} B"
    );

    // Verify embed_gather on real token_embd.weight matches manual Q2_0 dequant + inverse FWHT.
    let mut gathered_row = vec![0.0_f32; 2048];
    model
        .word_embeddings
        .embed_gather(&[42], None, &mut gathered_row)?;
    let raw_table = store.tensor_bytes("token_embd.weight")?;
    let row_bytes = GgufTensorType::Q2_0.byte_len_for_numel(2048)?;
    let mut manual_emb = vec![0.0_f32; 2048];
    dequant_q2_0_row(
        raw_table
            .get(42 * row_bytes..43 * row_bytes)
            .ok_or_else(|| Error::InvalidShape("real emb row 42 OOB".to_owned()))?,
        &mut manual_emb,
    )?;
    prism.unrotate_inverse_row_inplace(&mut manual_emb)?;
    let emb_err = gathered_row
        .iter()
        .zip(&manual_emb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        emb_err < 1e-6,
        "real token_embd embed_gather err: {emb_err}"
    );

    // Verify real layer-0 gate_proj CPU vs live Vulkan GPU parity via compact BonsaiTernary!
    let layer0 = model
        .layers
        .first()
        .ok_or_else(|| Error::Tensor("real Bonsai model missing layer 0".to_owned()))?;
    let flm_model::AttentionModule::Kda(kda0) = &layer0.attention else {
        return Err(Error::Tensor(
            "expected KDA layer 0 in real Qwen3.5 Bonsai".to_owned(),
        ));
    };
    let x_primal: Vec<f32> = (0..2048).map(|i| (idx_f32(i) * 0.13).sin()).collect();
    let mut host_proj = vec![0.0_f32; kda0.g_proj.out_features];
    kda0.g_proj.forward(&x_primal, &mut host_proj);
    assert!(host_proj.iter().all(|v| v.is_finite()) && host_proj.iter().any(|v| v.abs() > 1e-4));
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk) => {
            let gpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk);
            let reg = flm_ops::KernelRegistry::new(gpu_dev)?;
            let mut vulkan_proj = vec![0.0_f32; kda0.g_proj.out_features];
            let _plan = kda0
                .g_proj
                .forward_gpu(&reg, &x_primal, 1, &mut vulkan_proj)?;
            let gpu_err = vulkan_proj
                .iter()
                .zip(&host_proj)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                gpu_err < GPU_CPU_PARITY_TOL,
                "real Bonsai layer-0 g_proj CPU vs Vulkan GPU drift: {gpu_err}"
            );
        }
        Err(err) => {
            tracing::warn!(error = %err, "skipping real Bonsai Vulkan GPU parity (no GPU)");
        }
    }
    Ok(())
}
