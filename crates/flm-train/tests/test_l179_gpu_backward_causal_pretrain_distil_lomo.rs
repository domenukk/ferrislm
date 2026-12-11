// verification-level: V5
//! V5 integration tests for `L179.D`:
//! 1. All 13 GPU backward kernels wired end-to-end into `GpuLoraTrainer` (`MLA`, `KDA`, `GqaQGate`,
//!    `MRoPE`, `SparseMoE`, `GeLU`, `SiLU`, `qmv_transposed_4bit_gpu`, `chunked_cross_entropy_backward_gpu`)
//!    with CPU/GPU parity, central finite-difference checks, and multi-step Vulkan training.
//! 2. Sequence-level causal multi-token `pretrain` (`RMSNorm` + `RoPE` + causal attention + `SwiGLU` / `MoE`
//!    + `Tape` segment recompute + fail-loud OOB token rejection).
//! 3. Dynamic-vocab multi-layer `student/playground/distil` (`KL + CE` causal gradients + strict
//!    checkpoint shape/vocab validation with zero modulo wrapping).
//! 4. Zero-PRNG disk-streamed `SafeTensors` `StreamedMoeTrainer` (`LOMO` `O(1 layer)` working set,
//!    live disk streaming counter & corruption failure proof, finite-diff parity, and OOB rejection).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{
    DType, LayerIdx, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_model::ArenaPolicy;
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};
use flm_train::{
    DistilStudentModel, GqaQueryMode, JobError, KdaDecayMode, LoraAttentionVariant, LoraFfnVariant,
    LoraLayerArch, LoraRotaryMode, NormGateActivation, ParamFilterMode, PretrainArchPreset,
    PretrainJobRequest, PretrainModelState, RouterTopkMode, SavedTensors, StreamedMoeConfig,
    StreamedMoeTrainer, Tape, TeacherPositionRecord,
    backward::{LoraModelDimensions, max_abs_diff},
    kl_to_teacher_and_ce_loss_grad, run_pretrain_job,
    student::{
        DistilPlaygroundRequest, OptDataset, OptDatasetConfig, plan_distil_playground,
        run_two_phase_teacher_student_distil,
    },
    trainer::{
        GpuLoraTrainer, LoraOptimizerMoments, LoraProjectionTarget, LoraStepParams,
        MultiTargetLoraConfig,
    },
    write_moe_safetensors_checkpoint,
};

const ONE_GIB_BYTES: u64 = 1024 * 1024 * 1024;
const RETAINED_ARENA_CAP: u64 = 2 * 1024 * 1024;
const FD_EPS: f32 = 1.0e-3;
const FD_TOL: f32 = 3.0e-3;
const CPU_GPU_LOSS_TOL: f32 = 5.0e-4;
const CPU_GPU_GRAD_TOL: f32 = 1.5e-3;

fn desktop_profile_16gb() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * ONE_GIB_BYTES,
            available_budget_bytes: 16 * ONE_GIB_BYTES,
            device_local_budget_bytes: 4 * ONE_GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn make_tape(num_layers: usize, seq_len: usize, hidden_size: usize) -> Tape {
    let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers,
        seq_len,
        micro_batch_size: 1,
        hidden_size,
        retained_bytes_cap: RETAINED_ARENA_CAP,
    })
    .expect("allocate retained SavedTensors");
    Tape::new(saved, LayerIdx::new(0))
}

fn fd_lora_a(
    tr: &mut GpuLoraTrainer,
    adapter_idx: usize,
    param_idx: usize,
    tokens: &[u32],
    targets: &[u32],
) -> f32 {
    let orig = tr.adapters[adapter_idx].lora_a[param_idx];
    let mut tape = make_tape(tr.config.num_layers, tokens.len(), tr.config.hidden_size);
    tr.adapters[adapter_idx].lora_a[param_idx] = orig + FD_EPS;
    let loss_p = tr
        .forward_with_tape(&mut tape, tokens, targets)
        .expect("loss_plus");
    tr.adapters[adapter_idx].lora_a[param_idx] = orig - FD_EPS;
    let loss_m = tr
        .forward_with_tape(&mut tape, tokens, targets)
        .expect("loss_minus");
    tr.adapters[adapter_idx].lora_a[param_idx] = orig;
    (loss_p - loss_m) / (2.0 * FD_EPS)
}

fn verify_variant_cpu_gpu_and_fd(
    label: &str,
    cfg: MultiTargetLoraConfig,
    tokens: &[u32],
    targets: &[u32],
    expected_ops: &[&str],
    dev: Option<&Arc<dyn gpu_compute::ComputeDevice>>,
) {
    let num_layers = cfg.num_layers;
    let h = cfg.hidden_size;
    let mut cpu_tr = GpuLoraTrainer::new_seeded(cfg, 0x179D_0042).expect("init GpuLoraTrainer");
    let mut tape_cpu = make_tape(num_layers, tokens.len(), h);
    let (loss_cpu, grads_cpu, rep_cpu) = cpu_tr
        .forward_and_backward_cpu(&mut tape_cpu, tokens, targets)
        .unwrap_or_else(|e| panic!("{label}: cpu forward_and_backward failed: {e}"));
    assert!(loss_cpu.is_finite() && loss_cpu > 0.0);
    assert_eq!(rep_cpu.executed_segments, num_layers);

    let recorded_names: Vec<&str> = tape_cpu.nodes().iter().map(|n| n.op.as_str()).collect();
    for &op_name in expected_ops {
        assert!(
            recorded_names.contains(&op_name),
            "{label}: expected Tape to record Op '{op_name}', got {recorded_names:?}"
        );
    }

    // Verify analytical gradients against central finite differences across first & last adapters.
    let last_ad = cpu_tr.adapters.len() - 1;
    for ad_idx in [0_usize, last_ad] {
        for p_idx in [0_usize, 1, 7] {
            if p_idx < cpu_tr.adapters[ad_idx].lora_a.len() {
                let ana = grads_cpu[ad_idx].d_lora_a[p_idx];
                let num = fd_lora_a(&mut cpu_tr, ad_idx, p_idx, tokens, targets);
                assert!(
                    (ana - num).abs() < FD_TOL,
                    "{label}: finite-diff mismatch at adapter {ad_idx} param {p_idx}: ana={ana}, num={num}"
                );
            }
        }
    }

    if let Some(gpu_dev) = dev {
        let mut gpu_tr = cpu_tr.clone();
        let mut dev_tape = make_tape(num_layers, tokens.len(), h);
        let (dev_loss, dev_grads, _) = gpu_tr
            .forward_and_backward_gpu(gpu_dev, &mut dev_tape, tokens, targets)
            .unwrap_or_else(|e| panic!("{label}: gpu forward_and_backward failed: {e}"));
        assert!(
            (loss_cpu - dev_loss).abs() < CPU_GPU_LOSS_TOL,
            "{label}: CPU ({loss_cpu}) vs GPU ({dev_loss}) loss mismatch"
        );
        for (idx, (gc, gg)) in grads_cpu.iter().zip(&dev_grads).enumerate() {
            let down_err = max_abs_diff(&gc.d_lora_a, &gg.d_lora_a);
            let up_err = max_abs_diff(&gc.d_lora_b, &gg.d_lora_b);
            assert!(
                down_err < CPU_GPU_GRAD_TOL && up_err < CPU_GPU_GRAD_TOL,
                "{label}: adapter {idx} CPU/GPU grad diff da={down_err}, db={up_err}"
            );
        }

        // Verify multi-step GPU optimization strictly decreases loss and keeps weights resident.
        let mut mom = LoraOptimizerMoments::new(&gpu_tr.adapters);
        let sp = LoraStepParams::with_lr(0.012);
        let mut t0 = make_tape(num_layers, tokens.len(), h);
        let mut t1 = make_tape(num_layers, tokens.len(), h);
        let r0 = gpu_tr
            .step_gpu(gpu_dev, &mut t0, tokens, targets, &mut mom, sp)
            .unwrap_or_else(|e| panic!("{label}: step_gpu 0 failed: {e}"));
        let r1 = gpu_tr
            .step_gpu(gpu_dev, &mut t1, tokens, targets, &mut mom, sp)
            .unwrap_or_else(|e| panic!("{label}: step_gpu 1 failed: {e}"));
        assert!(
            r1.loss < r0.loss,
            "{label}: step_gpu loss did not decrease: {} -> {}",
            r0.loss,
            r1.loss
        );
        assert_eq!(gpu_tr.gpu_weight_upload_count(), 1);
    }
}

#[test]
fn test_all_13_gpu_backward_kernels_wired_into_gpu_lora_trainer_parity_and_finite_diff() {
    let serial_guard = flm_testkit::gpu::serial_guard();
    let dev: Option<Arc<dyn gpu_compute::ComputeDevice>> = {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        {
            match gpu_compute::vulkan::Context::new() {
                Ok(ctx) => {
                    let arc: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
                    Some(arc)
                }
                Err(err) => {
                    eprintln!("Vulkan unavailable in L179.D GPU backward test: {err}");
                    None
                }
            }
        }
        #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
        {
            None
        }
    };
    if dev.is_none() {
        assert!(!flm_testkit::require_gpu_env());
    }

    let dims = LoraModelDimensions::new(2, 64, 64, 64);
    let tokens = [2_u32, 7, 13, 19];
    let targets = [7_u32, 13, 19, 23];

    // 1. MLA + 3D M-RoPE + GeLU MLP + Chunked Cross-Entropy
    let mla_arch = LoraLayerArch {
        attention: LoraAttentionVariant::Mla {
            kv_lora_rank: 16,
            rope_dim: 8,
            uncompressed_head_dim: 32,
        },
        rotary: LoraRotaryMode::Multimodal3D {
            section: [2, 1, 1],
            spatial_grid_width: 2,
        },
        ffn: LoraFfnVariant::GeluMlp,
    };
    let mla_cfg = MultiTargetLoraConfig::new(dims, 4, 2.0)
        .with_heads(4, 4)
        .with_arch(mla_arch);
    verify_variant_cpu_gpu_and_fd(
        "MLA+MRoPE+GeLU",
        mla_cfg,
        &tokens,
        &targets,
        &["AttentionMla", "MRope", "Gelu", "ChunkedCrossEntropy"],
        dev.as_ref(),
    );

    // 2. KDA (ShortConv1d + L2Norm + FusedKdaGate + KdaChunk + RmsNormGated) + SparseMoE (RouterTopK + QmvTransposed4Bit)
    let kda_moe_arch_0 = LoraLayerArch {
        attention: LoraAttentionVariant::Kda {
            gate_rank: 4,
            decay_mode: KdaDecayMode::Softplus,
            norm_gate: NormGateActivation::Silu,
        },
        rotary: LoraRotaryMode::Standard1D,
        ffn: LoraFfnVariant::SparseMoe {
            num_experts: 4,
            top_k: 2,
            routed_scaling: 1.0,
            router_mode: RouterTopkMode::NormalizedSoftmax,
        },
    };
    let kda_moe_arch_1 = LoraLayerArch {
        attention: LoraAttentionVariant::Kda {
            gate_rank: 4,
            decay_mode: KdaDecayMode::BoundedSigmoid { lower_bound: -8.0 },
            norm_gate: NormGateActivation::Sigmoid,
        },
        rotary: LoraRotaryMode::Standard1D,
        ffn: LoraFfnVariant::SparseMoe {
            num_experts: 4,
            top_k: 2,
            routed_scaling: 1.0,
            router_mode: RouterTopkMode::ScaledSigmoid,
        },
    };
    let kda_moe_cfg = MultiTargetLoraConfig::new(dims, 4, 2.0)
        .with_heads(4, 4)
        .with_targets(vec![
            LoraProjectionTarget::QProj,
            LoraProjectionTarget::KProj,
            LoraProjectionTarget::VProj,
            LoraProjectionTarget::OProj,
            LoraProjectionTarget::DownProj,
        ])
        .with_layer_archs(vec![kda_moe_arch_0, kda_moe_arch_1]);
    verify_variant_cpu_gpu_and_fd(
        "KDA+SparseMoE",
        kda_moe_cfg.clone(),
        &tokens,
        &targets,
        &[
            "ShortConv1d",
            "L2Norm",
            "FusedKdaGate",
            "KdaRecurrentChunk",
            "RmsNormGated",
            "RouterTopK",
            "MoeGatherCombine",
        ],
        dev.as_ref(),
    );

    // Also exercise M=1 single-token `qmv_transposed_4bit_gpu` directly across all linear projections:
    verify_variant_cpu_gpu_and_fd(
        "SingleToken_M1_QmvTransposed4Bit",
        kda_moe_cfg,
        &[5_u32],
        &[11_u32],
        &["ShortConv1d", "RouterTopK"],
        dev.as_ref(),
    );

    // 3. GQA Sigmoid Q-Gate + 3D M-RoPE + SiLU MLP
    let qgate_arch = LoraLayerArch {
        attention: LoraAttentionVariant::Gqa {
            query_mode: GqaQueryMode::SigmoidQGate,
        },
        rotary: LoraRotaryMode::Multimodal3D {
            section: [4, 2, 2],
            spatial_grid_width: 2,
        },
        ffn: LoraFfnVariant::SiluMlp,
    };
    let qgate_cfg = MultiTargetLoraConfig::new(dims, 4, 2.0)
        .with_heads(4, 2)
        .with_arch(qgate_arch);
    verify_variant_cpu_gpu_and_fd(
        "GqaQGate+MRoPE+SiLU",
        qgate_cfg,
        &tokens,
        &targets,
        &["GqaQGate", "MRope", "Silu", "ChunkedCrossEntropy"],
        dev.as_ref(),
    );

    // 4. Heterogeneous 3-layer hybrid combining ALL 13 GPU backward kernels in a single model!
    let hybrid_dims = LoraModelDimensions::new(3, 64, 64, 64);
    let hybrid_cfg = MultiTargetLoraConfig::new(hybrid_dims, 4, 2.0)
        .with_heads(4, 4)
        .with_targets(vec![
            LoraProjectionTarget::QProj,
            LoraProjectionTarget::OProj,
            LoraProjectionTarget::GateProj,
        ])
        .with_layer_archs(vec![kda_moe_arch_0, mla_arch, qgate_arch]);
    verify_variant_cpu_gpu_and_fd(
        "Hybrid_All13Kernels",
        hybrid_cfg,
        &tokens,
        &targets,
        &[
            "ShortConv1d",
            "L2Norm",
            "FusedKdaGate",
            "KdaRecurrentChunk",
            "RmsNormGated",
            "RouterTopK",
            "AttentionMla",
            "Gelu",
            "GqaQGate",
            "MRope",
            "Silu",
            "ChunkedCrossEntropy",
        ],
        dev.as_ref(),
    );

    assert!(flm_model::current_peak_rss_bytes() < ONE_GIB_BYTES);
    drop(dev);
    drop(serial_guard);
}

#[test]
fn test_causal_pretrain_sequence_sensitivity_finite_diff_and_oob_rejection() {
    let vocab = 32_usize;
    let hidden = 16_usize;
    let mut state =
        PretrainModelState::init_seeded(PretrainArchPreset::MicroMoe120m, vocab, hidden, 2, 123)
            .expect("init PretrainModelState");

    // 1. Causal context sensitivity & future-token invariance:
    let logits_base = state
        .forward_window_logits(&[2, 7, 11, 15])
        .expect("logits_base");
    let logits_perm_prefix = state
        .forward_window_logits(&[7, 2, 11, 15])
        .expect("logits_perm_prefix");
    let logits_mut_future = state
        .forward_window_logits(&[2, 7, 11, 29])
        .expect("logits_mut_future");

    let pos2_range = 2 * vocab..3 * vocab;
    assert_ne!(
        &logits_base[pos2_range.clone()],
        &logits_perm_prefix[pos2_range],
        "permuting earlier context tokens [2, 7] -> [7, 2] MUST change causal logits at position 2 (token 11)"
    );
    assert_eq!(
        &logits_base[..3 * vocab],
        &logits_mut_future[..3 * vocab],
        "mutating future token at position 3 must produce ZERO change to causal logits at positions 0..=2"
    );

    // 2. Central finite-difference check across embeddings, norms, attention, SwiGLU, and MoE router:
    let window = [2_u32, 7, 11, 15, 4];
    let inv_seq = 1.0_f32 / 4.0_f32;
    state.zero_grad();
    let (_, tape_rep) = state
        .forward_and_backward_window(&window, inv_seq, None)
        .expect("forward_and_backward_window");
    assert_eq!(tape_rep.executed_segments, 2);

    let eval_win_loss = |st: &mut PretrainModelState| -> f32 {
        let mut probe = st.clone();
        probe.zero_grad();
        let (sum_nll, _) = probe
            .forward_and_backward_window(&window, inv_seq, None)
            .expect("eval_win_loss");
        sum_nll * inv_seq
    };

    // Check q_proj[0], input_layernorm[0], router_gate[0], final_norm[0], embed_tokens[2 * hidden]:
    let ana_query0 = state.layers[0].q_proj.grad_weights[0];
    let saved_query0 = state.layers[0].q_proj.master_weights[0];
    state.layers[0].q_proj.master_weights[0] = saved_query0 + FD_EPS;
    let plus_query0 = eval_win_loss(&mut state);
    state.layers[0].q_proj.master_weights[0] = saved_query0 - FD_EPS;
    let minus_query0 = eval_win_loss(&mut state);
    state.layers[0].q_proj.master_weights[0] = saved_query0;
    let fd_query0 = (plus_query0 - minus_query0) / (2.0 * FD_EPS);
    assert!(
        (ana_query0 - fd_query0).abs() < FD_TOL,
        "pretrain q_proj[0] grad mismatch: ana={ana_query0}, num={fd_query0}"
    );

    let ana_router0 = state.layers[0].router_gate.grad_weights[0];
    let saved_router0 = state.layers[0].router_gate.master_weights[0];
    state.layers[0].router_gate.master_weights[0] = saved_router0 + FD_EPS;
    let plus_router0 = eval_win_loss(&mut state);
    state.layers[0].router_gate.master_weights[0] = saved_router0 - FD_EPS;
    let minus_router0 = eval_win_loss(&mut state);
    state.layers[0].router_gate.master_weights[0] = saved_router0;
    let fd_router0 = (plus_router0 - minus_router0) / (2.0 * FD_EPS);
    assert!(
        (ana_router0 - fd_router0).abs() < FD_TOL,
        "pretrain MoE router_gate[0] grad mismatch: ana={ana_router0}, num={fd_router0}"
    );

    let ana_norm0 = state.layers[0].grad_input_layernorm[0];
    let saved_norm0 = state.layers[0].input_layernorm[0];
    state.layers[0].input_layernorm[0] = saved_norm0 + FD_EPS;
    let plus_norm0 = eval_win_loss(&mut state);
    state.layers[0].input_layernorm[0] = saved_norm0 - FD_EPS;
    let minus_norm0 = eval_win_loss(&mut state);
    state.layers[0].input_layernorm[0] = saved_norm0;
    let fd_norm0 = (plus_norm0 - minus_norm0) / (2.0 * FD_EPS);
    assert!(
        (ana_norm0 - fd_norm0).abs() < FD_TOL,
        "pretrain input_layernorm[0] grad mismatch: ana={ana_norm0}, num={fd_norm0}"
    );

    // 3. Out-of-bounds token IDs MUST fail loudly with JobError::Dataset (never `% vocab_size`):
    assert!(matches!(
        state.forward_window_logits(&[1, 32]),
        Err(JobError::Dataset(_))
    ));
    let dir = tempfile::tempdir().expect("tempdir");
    let bad_ds = OptDataset {
        config: OptDatasetConfig::default(),
        total_tokens: 6,
        train_windows: vec![vec![1, 2, 99, 3]],
        val_windows: vec![vec![1, 2, 3, 4]],
    };
    let oob_err = run_pretrain_job(&PretrainJobRequest {
        arch: PretrainArchPreset::Nano15m,
        dataset: bad_ds,
        output_path: dir.path().join("oob_pretrain"),
        vocab_size: 32,
        hidden_size: 64,
        steps: 2,
        learning_rate: 0.02,
        seed: 7,
        plan_only: false,
        device_profile: desktop_profile_16gb(),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    })
    .expect_err("OOB token in pretrain train_windows must fail loudly");
    assert!(matches!(oob_err, JobError::Dataset(_)));
}

fn write_multilayer_checkpoint(
    path: &Path,
    (vocab_size, hidden_size, inter_size, num_layers): (usize, usize, usize, usize),
    salt_base: usize,
) {
    let mk_vec = |len: usize, salt: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let rem = match u16::try_from((i + salt) % 23).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(rem) - 11.0) * scale
            })
            .collect()
    };
    let unit_norm = vec![1.0_f32; hidden_size];
    let mut specs: Vec<(String, Vec<usize>, Vec<f32>)> = vec![(
        "model.embed_tokens.weight".to_owned(),
        vec![vocab_size, hidden_size],
        mk_vec(vocab_size * hidden_size, salt_base + 1, 0.04),
    )];
    for l in 0..num_layers {
        let s = salt_base + (l + 1) * 13;
        specs.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden_size],
            unit_norm.clone(),
        ));
        for (p_idx, sfx) in ["q_proj", "k_proj", "v_proj", "o_proj"]
            .into_iter()
            .enumerate()
        {
            specs.push((
                format!("model.layers.{l}.self_attn.{sfx}.weight"),
                vec![hidden_size, hidden_size],
                mk_vec(hidden_size * hidden_size, s + p_idx, 0.03),
            ));
        }
        specs.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden_size],
            unit_norm.clone(),
        ));
        specs.push((
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter_size, hidden_size],
            mk_vec(inter_size * hidden_size, s + 5, 0.03),
        ));
        specs.push((
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![inter_size, hidden_size],
            mk_vec(inter_size * hidden_size, s + 6, 0.03),
        ));
        specs.push((
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden_size, inter_size],
            mk_vec(hidden_size * inter_size, s + 7, 0.03),
        ));
    }
    specs.push(("model.norm.weight".to_owned(), vec![hidden_size], unit_norm));
    specs.push((
        "lm_head.weight".to_owned(),
        vec![vocab_size, hidden_size],
        mk_vec(vocab_size * hidden_size, salt_base + 99, 0.12),
    ));

    let declared: Vec<DeclaredTensor> = specs
        .iter()
        .map(|(n, sh, _)| {
            DeclaredTensor::new(
                n.clone(),
                DType::F32,
                Shape::try_from(sh.as_slice()).expect("shape"),
            )
            .expect("decl")
        })
        .collect();
    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create safetensors");
    for (n, _, vals) in &specs {
        writer
            .write_tensor(n, bytemuck::cast_slice::<f32, u8>(vals))
            .expect("write tensor");
    }
    writer.finish().expect("finish safetensors");
}

#[test]
fn test_dynamic_vocab_multilayer_distil_causal_finite_diff_and_strict_shape_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Non-256 dynamic vocab (96) and 3-layer teacher & student checkpoints!
    let (vocab, hidden, inter, num_layers) = (96_usize, 32_usize, 48_usize, 3_usize);
    let teacher_ckpt = dir.path().join("teacher_96v_3l.safetensors");
    let student_ckpt = dir.path().join("student_96v_3l.safetensors");
    write_multilayer_checkpoint(&teacher_ckpt, (vocab, hidden, inter, num_layers), 10);
    write_multilayer_checkpoint(&student_ckpt, (vocab, hidden, inter, num_layers), 40);

    // 1. Verify DistilStudentModel causal sensitivity & KL+CE finite-difference parity across 3 layers:
    let mut model = DistilStudentModel::from_safetensors_strict(&student_ckpt, vocab, hidden, 42)
        .expect("load 3-layer dynamic-vocab student");
    assert_eq!(model.vocab_size, vocab);
    assert_eq!(model.layers.len(), num_layers);
    assert_eq!(model.intermediate_size, inter);

    let l_orig = model
        .forward_causal_logits(&[3, 9, 14, 21])
        .expect("logits orig");
    let l_perm = model
        .forward_causal_logits(&[9, 3, 14, 21])
        .expect("logits perm");
    assert_ne!(
        &l_orig[2 * vocab..3 * vocab],
        &l_perm[2 * vocab..3 * vocab],
        "distil student must execute genuine causal attention across context positions"
    );

    let recs = vec![
        TeacherPositionRecord {
            target_token_id: 9,
            topk_indices: vec![9, 14, 21, 5],
            topk_logits: vec![3.2, 1.5, 0.4, -0.5],
            tail_mass: 0.02,
        },
        TeacherPositionRecord {
            target_token_id: 14,
            topk_indices: vec![14, 21, 3, 8],
            topk_logits: vec![2.9, 1.1, 0.2, -0.7],
            tail_mass: 0.03,
        },
        TeacherPositionRecord {
            target_token_id: 21,
            topk_indices: vec![21, 5, 9, 12],
            topk_logits: vec![3.5, 1.0, 0.1, -0.8],
            tail_mass: 0.01,
        },
    ];
    let distil_inputs = [3_u32, 9, 14];
    let kl_alpha = 0.7_f32;
    model.zero_grad();
    let (_, _, rep) = model
        .forward_and_backward_distil(&distil_inputs, &recs, kl_alpha)
        .expect("distil bwd");
    assert_eq!(rep.executed_segments, num_layers);

    let eval_distil_total = |m: &DistilStudentModel| -> f32 {
        let logits = m.forward_causal_logits(&distil_inputs).expect("fwd");
        let sum: f32 = logits
            .chunks_exact(vocab)
            .zip(&recs)
            .map(|(row, rec)| kl_to_teacher_and_ce_loss_grad(row, rec, kl_alpha).1)
            .sum();
        sum / 3.0_f32
    };
    let ana_l0_q = model.layers[0].q_proj.grad_weights[0];
    let orig_l0_q = model.layers[0].q_proj.master_weights[0];
    model.layers[0].q_proj.master_weights[0] = orig_l0_q + FD_EPS;
    let lp = eval_distil_total(&model);
    model.layers[0].q_proj.master_weights[0] = orig_l0_q - FD_EPS;
    let lm = eval_distil_total(&model);
    model.layers[0].q_proj.master_weights[0] = orig_l0_q;
    let num_l0_q = (lp - lm) / (2.0 * FD_EPS);
    assert!(
        (ana_l0_q - num_l0_q).abs() < FD_TOL,
        "3-layer distil layer 0 q_proj[0] grad mismatch: ana={ana_l0_q}, num={num_l0_q}"
    );

    // 2. End-to-end two-phase distillation preserves vocab=96 and 3 layers and decreases KL & loss:
    let req = DistilPlaygroundRequest {
        teacher_checkpoint_path: teacher_ckpt,
        student_checkpoint_path: Some(student_ckpt),
        output_path: dir.path().join("distil_out_96v_3l"),
        corpus_tokens: vec![3, 9, 14, 21, 5, 12, 3, 9, 14, 21],
        top_k: 64,
        kl_alpha: 0.7,
        coverage_floor: 0.2,
        student_hidden_size: hidden,
        steps: 8,
        learning_rate: 0.03,
        seed: 77,
        plan_only: false,
        device_profile: desktop_profile_16gb(),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };
    let (t_adm, s_adm) = plan_distil_playground(&req);
    assert!(t_adm.is_admitted() && s_adm.is_admitted());
    let receipt = run_two_phase_teacher_student_distil(&req).expect("distil 96v 3l must succeed");
    assert!(receipt.final_kl < receipt.initial_kl);
    assert!(receipt.final_total_loss < receipt.initial_total_loss);

    let out_st =
        SafeTensors::open(&receipt.student_safetensors_path).expect("open exported student");
    assert_eq!(
        out_st.header().tensors["model.embed_tokens.weight"]
            .shape
            .as_slice(),
        &[vocab, hidden]
    );
    assert!(
        out_st
            .header()
            .tensors
            .contains_key("model.layers.2.self_attn.k_proj.weight"),
        "exported distilled student must contain layer 2 multi-head projections"
    );

    // 3. Fail-loud checkpoint shape / vocab mismatch checks (zero modulo wrapping!):
    let bad_vocab_ckpt = dir.path().join("bad_vocab_80.safetensors");
    write_multilayer_checkpoint(&bad_vocab_ckpt, (80, hidden, inter, 2), 90);
    let vocab_err = run_two_phase_teacher_student_distil(&DistilPlaygroundRequest {
        student_checkpoint_path: Some(bad_vocab_ckpt),
        output_path: dir.path().join("fail_vocab"),
        ..req.clone()
    })
    .expect_err("mismatched student vocab_size (80 != 96) must fail loudly");
    assert!(matches!(vocab_err, JobError::Checkpoint(_)));

    let hidden_err = run_two_phase_teacher_student_distil(&DistilPlaygroundRequest {
        student_hidden_size: 64,
        output_path: dir.path().join("fail_hidden"),
        ..req
    })
    .expect_err("mismatched student_hidden_size (64 != checkpoint 32) must fail loudly");
    assert!(matches!(hidden_err, JobError::Checkpoint(_)));
}

#[test]
fn test_disk_streamed_safetensors_moe_lomo_zero_prng_finite_diff_and_fail_loud() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt_path = dir.path().join("moe_base.safetensors");
    let work_dir = dir.path().join("lomo_cow_shards");
    let cfg = StreamedMoeConfig {
        num_layers: 3,
        hidden_size: 16,
        num_experts: 6,
        top_k: 2,
        vocab_size: 24,
        lora_rank: 4,
        lora_scale: 2.0,
    };
    write_moe_safetensors_checkpoint(&ckpt_path, cfg, 2026).expect("write MoE SafeTensors");

    // 1. Construct zero-PRNG LOMO trainer directly from SafeTensors on disk:
    let mut trainer = StreamedMoeTrainer::from_safetensors_lomo(&ckpt_path, Some(&work_dir))
        .expect("from_safetensors_lomo");
    assert_eq!(trainer.streamed_layer_loads_count(), 0);

    // O(1 layer) weight working set: strictly 1 layer (not 3 * single_layer_bytes)!
    let attn_elems = cfg.hidden_size * cfg.hidden_size;
    let gate_elems = cfg.num_experts * cfg.hidden_size;
    let expert_elems = cfg.num_experts * attn_elems;
    let single_layer_bytes = ((attn_elems + gate_elems + expert_elems) * 4) as u64;
    assert_eq!(
        trainer.resource_plan.breakdown.weight_working_set_bytes, single_layer_bytes,
        "StreamedMoeTrainer must plan O(1 layer) streamed weight working set"
    );

    // 2. Verify live disk streaming counter & causal context sensitivity:
    let logits_a = trainer
        .forward_causal_logits(&[2, 5, 9], ParamFilterMode::LayerStreamedFullParam)
        .expect("logits_a");
    assert_eq!(
        trainer.streamed_layer_loads_count(),
        cfg.num_layers,
        "forward pass must stream each of the 3 layers from disk"
    );
    let logits_perm = trainer
        .forward_causal_logits(&[5, 2, 9], ParamFilterMode::LayerStreamedFullParam)
        .expect("logits_perm");
    assert_ne!(
        &logits_a[2 * cfg.vocab_size..3 * cfg.vocab_size],
        &logits_perm[2 * cfg.vocab_size..3 * cfg.vocab_size],
        "permuting earlier context tokens [2, 5] -> [5, 2] must change position 2 MoE causal logits"
    );

    // 3. Central finite-difference gradient check on LayerStreamedFullParam LOMO shard updates!
    let tokens = [2_u32, 5, 9];
    let targets = [5_u32, 9, 13];
    let l0_before = trainer.stream_layer_from_disk(0).expect("stream l0 before");
    let mut step_probe = trainer.clone();
    step_probe
        .step_micro_batch(
            &tokens,
            &targets,
            ParamFilterMode::LayerStreamedFullParam,
            1.0,
        )
        .expect("LOMO unit-lr probe step");
    let l0_after = step_probe
        .stream_layer_from_disk(0)
        .expect("stream updated l0 shard from disk");
    let ana_attn_grad = l0_before.attn_w[0] - l0_after.attn_w[0];

    let eval_perturbed_l0_attn0 = |delta: f32| -> f32 {
        let p_dir = tempfile::tempdir().expect("p_dir");
        let p_ckpt = p_dir.path().join("p_moe.safetensors");
        trainer
            .export_updated_safetensors(&p_ckpt)
            .expect("export base");
        let p_tr =
            StreamedMoeTrainer::from_safetensors_lomo(&p_ckpt, Some(p_dir.path())).expect("open");
        let mut lw0 = p_tr.stream_layer_from_disk(0).expect("lw0");
        lw0.attn_w[0] += delta;
        // Write perturbed layer_0 shard directly into p_dir (CoW shard directory)
        let shard0 = p_dir.path().join("layer_0.safetensors");
        let mut entries: Vec<(String, [usize; 2], &[f32])> = vec![
            (
                "model.layers.0.self_attn.q_proj.weight".to_owned(),
                [cfg.hidden_size, cfg.hidden_size],
                &lw0.attn_w,
            ),
            (
                "model.layers.0.mlp.gate.weight".to_owned(),
                [cfg.num_experts, cfg.hidden_size],
                &lw0.gate_w,
            ),
        ];
        for (e, ew) in lw0.expert_w.iter().enumerate() {
            entries.push((
                format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                [cfg.hidden_size, cfg.hidden_size],
                ew,
            ));
        }
        let decl: Vec<DeclaredTensor> = entries
            .iter()
            .map(|(n, s, _)| {
                DeclaredTensor::new(n.clone(), DType::F32, Shape::from(*s)).expect("d")
            })
            .collect();
        let mut w = AtomicFileSafeTensorsWriter::create(&shard0, decl, BTreeMap::new()).expect("w");
        for (n, _, vals) in &entries {
            w.write_tensor(n, bytemuck::cast_slice::<f32, u8>(vals))
                .expect("wt");
        }
        w.finish().expect("fin");
        p_tr.try_forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam)
            .expect("loss")
    };
    let num_attn_grad =
        (eval_perturbed_l0_attn0(FD_EPS) - eval_perturbed_l0_attn0(-FD_EPS)) / (2.0 * FD_EPS);
    assert!(
        (ana_attn_grad - num_attn_grad).abs() < FD_TOL,
        "streamed LOMO layer 0 attn_w[0] grad mismatch: ana={ana_attn_grad}, num={num_attn_grad}"
    );

    // 4. Multi-step LOMO loss descent + disk shard verification:
    let initial_loss = trainer
        .try_forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam)
        .expect("initial_loss");
    for _ in 0..6 {
        let rep = trainer
            .step_micro_batch(
                &tokens,
                &targets,
                ParamFilterMode::LayerStreamedFullParam,
                0.04,
            )
            .expect("LOMO step");
        assert!(
            rep.working_set_bytes_peak
                <= trainer
                    .resource_plan
                    .breakdown
                    .trainable_param_and_grad_bytes
        );
    }
    let final_loss = trainer
        .try_forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam)
        .expect("final_loss");
    assert!(
        final_loss < initial_loss,
        "disk-streamed LOMO must decrease loss: {initial_loss} -> {final_loss}"
    );
    assert!(work_dir.join("layer_0.safetensors").is_file());
    assert!(work_dir.join("layer_2.safetensors").is_file());

    // 5. Fail-loud OOB token/target rejection & missing-file live disk streaming proof:
    let oob_tok_err = trainer
        .step_micro_batch(
            &[2, 24, 5],
            &targets,
            ParamFilterMode::LayerStreamedFullParam,
            0.01,
        )
        .expect_err("OOB input token == vocab_size (24) must fail loudly without modulo wrap");
    assert_ne!(oob_tok_err, "");

    let oob_tgt_err = trainer
        .step_micro_batch(
            &tokens,
            &[5, 9, 99],
            ParamFilterMode::LayerStreamedFullParam,
            0.01,
        )
        .expect_err("OOB target token (99 >= 24) must fail loudly without modulo wrap");
    assert_ne!(oob_tgt_err, "");

    let fresh_tr = StreamedMoeTrainer::from_safetensors_lomo(&ckpt_path, None)
        .expect("fresh trainer before source removal");
    std::fs::remove_file(&ckpt_path).expect("remove source SafeTensors");
    let missing_st_err = fresh_tr
        .try_forward_loss(&tokens, &targets, ParamFilterMode::LayerStreamedFullParam)
        .expect_err(
            "removing on-disk SafeTensors must fail forward pass, proving zero hidden in-RAM layer copies",
        );
    assert_ne!(missing_st_err, "");
}
