// verification-level: V5
//! Gate R regression suite for Wave 3D `flm-train` P0 remediations:
//! 1. `write_peft_adapter_bundle` step checkpoints preserve exact `(layer, submodule, target)` layout
//!    and heterogeneous `(in_features, out_features)` shapes (`LoadedAdapterBundle::load` round-trip).
//! 2. `load_dataset_records` wires `JsonlSftDataset` (`ChatTemplate` + prompt masking), rejects
//!    malformed SFT roles, and rejects out-of-bounds token IDs without modulo (`% vocab_size`) wrapping.
//! 3. `watchdog_check_job_resources` evaluates live observed host/device/scratch-disk bytes at each
//!    step boundary rather than static `plan.*` estimates.
//! 4. `run_finetune_job_controlled_with_device` is re-exported at crate root, wires `LrSchedule`,
//!    and keeps GPU base/LoRA weights resident across steps without re-uploading every step.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_train::{
    FinetuneJobRequest, FinetuneJobStatus, JobError, JobResourceLimits, LoadedAdapterBundle,
    LrSchedule, Tape, run_finetune_job_controlled, run_finetune_job_controlled_with_device,
    run_finetune_job_with_schedule_and_device,
    trainer::{
        ALL_LORA_PROJECTION_TARGETS, GpuLoraTrainer, LoraOptimizerMoments, LoraProjectionTarget,
        LoraStepParams, MultiTargetLoraConfig,
    },
};

const ONE_GIB_BYTES: u64 = 1024 * 1024 * 1024;
const HIDDEN_SIZE: usize = 64;
const KV_DIM: usize = 32;
const INTERMEDIATE_SIZE: usize = 128;
const VOCAB_SIZE: usize = 64;
const NUM_LAYERS: usize = 2;
const LORA_RANK: usize = 4;
const LORA_ALPHA: f32 = 8.0;

fn desktop_profile(vram_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 4 * ONE_GIB_BYTES,
            available_budget_bytes: 2 * ONE_GIB_BYTES,
            device_local_budget_bytes: vram_bytes,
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

fn write_heterogeneous_base_checkpoint(path: &Path) {
    let val = |idx: usize, salt: usize| {
        let rem = match u16::try_from((idx + salt) % 19).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        (f32::from(rem) - 9.0) * 0.025
    };
    let mk_bytes = |count: usize, salt: usize| -> Vec<u8> {
        (0..count)
            .flat_map(|i| val(i, salt).to_le_bytes())
            .collect()
    };

    let mut specs: Vec<(String, [usize; 2], Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".to_owned(),
            [VOCAB_SIZE, HIDDEN_SIZE],
            mk_bytes(VOCAB_SIZE * HIDDEN_SIZE, 1),
        ),
        (
            "lm_head.weight".to_owned(),
            [VOCAB_SIZE, HIDDEN_SIZE],
            mk_bytes(VOCAB_SIZE * HIDDEN_SIZE, 2),
        ),
    ];

    for layer_idx in 0..NUM_LAYERS {
        for target in ALL_LORA_PROJECTION_TARGETS {
            let (in_f, out_f) = target.io_dims(HIDDEN_SIZE, KV_DIM, INTERMEDIATE_SIZE);
            let name = format!(
                "model.layers.{layer_idx}.{}.{}.weight",
                target.submodule_str(),
                target.as_str()
            );
            specs.push((
                name,
                [out_f, in_f],
                mk_bytes(out_f * in_f, layer_idx * 11 + target.slot_index() + 3),
            ));
        }
    }

    let declared: Vec<DeclaredTensor> = specs
        .iter()
        .map(|(name, shape, _)| {
            DeclaredTensor::new(name.clone(), DType::F32, Shape::from(*shape))
                .expect("declare tensor")
        })
        .collect();
    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create safetensors writer");
    for (name, _, bytes) in &specs {
        writer.write_tensor(name, bytes).expect("write tensor");
    }
    let _receipt = writer.finish().expect("finish safetensors");
}

#[test]
fn test_peft_step_checkpoint_bundle_exact_layout_and_roundtrip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base_ckpt = tmp.path().join("base.safetensors");
    write_heterogeneous_base_checkpoint(&base_ckpt);
    let ds_path = tmp.path().join("train.jsonl");
    std::fs::write(
        &ds_path,
        "{\"input_ids\":[2,5,8,11],\"labels\":[5,8,11,14]}\n",
    )
    .expect("write dataset");

    let job_dir = tmp.path().join("job_step_ckpt");
    let req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(ds_path),
        output_adapter_dir: tmp.path().join("out_adapter"),
        job_dir: job_dir.clone(),
        rank: LORA_RANK,
        alpha: LORA_ALPHA,
        target_modules: ALL_LORA_PROJECTION_TARGETS
            .map(|t: LoraProjectionTarget| t.as_str().to_owned())
            .to_vec(),
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 3,
        learning_rate: 0.008,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: Some(1),
        resource_limits: None,
        device_profile: desktop_profile(0),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };

    let receipt = run_finetune_job_controlled(&req, None, None, None)
        .expect("paused step-1 finetune must succeed");
    assert_eq!(receipt.status, FinetuneJobStatus::Paused);

    let step_adapter_dir = job_dir.join("step_adapter");
    let step_bundle = LoadedAdapterBundle::load(&step_adapter_dir)
        .expect("step_adapter directory must round-trip cleanly via LoadedAdapterBundle::load");

    // 2 layers * 7 target projections = 14 exact LoRA delta pairs (NOT 98 corrupt tensors!).
    assert_eq!(
        step_bundle.deltas.len(),
        NUM_LAYERS * ALL_LORA_PROJECTION_TARGETS.len(),
        "step_adapter must contain exactly 14 LoRA delta pairs, got {}",
        step_bundle.deltas.len()
    );

    for layer_idx in 0..NUM_LAYERS {
        for target in ALL_LORA_PROJECTION_TARGETS {
            let key = format!(
                "model.layers.{layer_idx}.{}.{}",
                target.submodule_str(),
                target.as_str()
            );
            let delta = step_bundle
                .deltas
                .get(&key)
                .unwrap_or_else(|| panic!("missing expected PEFT delta '{key}' in step_adapter"));
            let (exp_in, exp_out) = target.io_dims(HIDDEN_SIZE, KV_DIM, INTERMEDIATE_SIZE);
            assert_eq!(
                (delta.in_features, delta.out_features, delta.rank),
                (exp_in, exp_out, LORA_RANK),
                "corrupt dimensions on step_adapter tensor '{key}'"
            );
        }
    }
}

#[test]
fn test_sft_dataset_rejects_oob_tokens_and_invalid_chat_roles_without_modulo_wrap() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base_ckpt = tmp.path().join("base.safetensors");
    write_heterogeneous_base_checkpoint(&base_ckpt);

    // 1. Out-of-bounds token ID (999 >= VOCAB_SIZE=64) must fail loudly with JobError::Dataset, never wrap via `% vocab_size`.
    let oob_ds = tmp.path().join("oob.jsonl");
    std::fs::write(
        &oob_ds,
        "{\"input_ids\":[1,999,3,4],\"labels\":[2,3,4,5]}\n",
    )
    .expect("write oob dataset");

    let oob_req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(oob_ds),
        output_adapter_dir: tmp.path().join("out_oob"),
        job_dir: tmp.path().join("job_oob"),
        rank: LORA_RANK,
        alpha: LORA_ALPHA,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 1,
        learning_rate: 0.01,
        seed: 7,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile(0),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };

    let oob_err = run_finetune_job_controlled(&oob_req, None, None, None)
        .expect_err("OOB token ID >= vocab_size must be rejected rather than modulo-wrapped");
    assert!(
        matches!(oob_err, JobError::Dataset(_)),
        "expected JobError::Dataset for OOB token ID, got {oob_err:?}"
    );

    // 2. Malformed chat SFT JSONL (missing assistant message) must be rejected by JsonlSftDataset
    //    rather than tokenized as literal raw JSON text.
    let no_assistant_ds = tmp.path().join("no_assistant.jsonl");
    std::fs::write(
        &no_assistant_ds,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}\n",
    )
    .expect("write no_assistant dataset");

    let mut bad_chat_req = oob_req;
    bad_chat_req.dataset_jsonl_path = Some(no_assistant_ds);
    bad_chat_req.job_dir = tmp.path().join("job_bad_chat");
    let chat_err = run_finetune_job_controlled(&bad_chat_req, None, None, None).expect_err(
        "chat JSONL without assistant message must fail instead of raw-JSON tokenizing",
    );
    assert!(
        matches!(chat_err, JobError::Dataset(_)),
        "expected JobError::Dataset for malformed chat SFT JSONL, got {chat_err:?}"
    );
}

#[test]
fn test_watchdog_checks_live_scratch_disk_usage_not_static_plan() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let base_ckpt = tmp.path().join("base.safetensors");
    write_heterogeneous_base_checkpoint(&base_ckpt);
    let ds_path = tmp.path().join("train.jsonl");
    std::fs::write(
        &ds_path,
        "{\"input_ids\":[2,5,8,11],\"labels\":[5,8,11,14]}\n",
    )
    .expect("write dataset");

    // Static `plan.scratch_disk_bytes` for rank=4 is 32,768 B (32 KiB). Pre-populating `job_dir`
    // with a 48 KiB scratch artifact + step-1 checkpoint (> 50 KiB total live disk bytes) while
    // setting `max_scratch_bytes = 40_960` (40 KiB > static 32 KiB plan!) exposes the static-plan
    // watchdog bug: static `32_768 <= 40_960` falsely passes, whereas live disk > 40_960 trips!
    let job_dir = tmp.path().join("job_scratch_cap");
    std::fs::create_dir_all(&job_dir).expect("create job_dir");
    std::fs::write(job_dir.join("prior_scratch.bin"), vec![0xAB_u8; 49_152])
        .expect("write prior scratch");

    let req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(ds_path),
        output_adapter_dir: tmp.path().join("out_scratch_cap"),
        job_dir,
        rank: LORA_RANK,
        alpha: LORA_ALPHA,
        target_modules: vec!["q_proj".to_owned()],
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 2,
        learning_rate: 0.01,
        seed: 99,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: Some(JobResourceLimits {
            max_host_bytes: ONE_GIB_BYTES,
            max_device_bytes: ONE_GIB_BYTES,
            max_scratch_bytes: 40_960,
        }),
        device_profile: desktop_profile(0),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };

    let err = run_finetune_job_controlled(&req, None, None, None)
        .expect_err("live job_dir scratch disk usage > 40 KiB must trip ResourceCapExceeded");
    match err {
        JobError::ResourceCapExceeded { observed, cap, .. } => {
            assert_eq!(cap, 40_960);
            assert!(
                observed > 40_960,
                "observed live scratch disk bytes ({observed}) must exceed 40960 B cap"
            );
        }
        other => panic!("expected JobError::ResourceCapExceeded, got {other:?}"),
    }
}

#[test]
fn test_root_reexport_with_device_chat_sft_schedule_and_single_gpu_upload() {
    let serial_guard = flm_testkit::gpu::serial_guard();
    let tmp = tempfile::tempdir().expect("tempdir");

    // Build a 320-vocab base checkpoint so default_bpe_tokenizer() (0..272) fits with 0 modulo wrap.
    let sft_vocab = 320_usize;
    let base_ckpt = tmp.path().join("base_320.safetensors");
    let mk_bytes = |count: usize, salt: usize| -> Vec<u8> {
        (0..count)
            .flat_map(|i| {
                let rem = match u16::try_from((i + salt) % 19).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                ((f32::from(rem) - 9.0) * 0.025).to_le_bytes()
            })
            .collect()
    };
    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([sft_vocab, HIDDEN_SIZE]),
        )
        .expect("decl embed"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            DType::F32,
            Shape::from([HIDDEN_SIZE, HIDDEN_SIZE]),
        )
        .expect("decl q_proj"),
        DeclaredTensor::new(
            "lm_head.weight".to_owned(),
            DType::F32,
            Shape::from([sft_vocab, HIDDEN_SIZE]),
        )
        .expect("decl lm_head"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(&base_ckpt, declared, BTreeMap::new())
        .expect("create writer");
    writer
        .write_tensor(
            "model.embed_tokens.weight",
            &mk_bytes(sft_vocab * HIDDEN_SIZE, 1),
        )
        .expect("write embed");
    writer
        .write_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            &mk_bytes(HIDDEN_SIZE * HIDDEN_SIZE, 2),
        )
        .expect("write q_proj");
    writer
        .write_tensor("lm_head.weight", &mk_bytes(sft_vocab * HIDDEN_SIZE, 3))
        .expect("write lm_head");
    writer.finish().expect("finish base_320");

    let chat_ds = tmp.path().join("chat_sft.jsonl");
    std::fs::write(
        &chat_ds,
        concat!(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello world\"}]}\n",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"ping\"},{\"role\":\"assistant\",\"content\":\"pong reply\"}]}\n",
        ),
    )
    .expect("write chat_sft.jsonl");

    let dev: Option<std::sync::Arc<dyn gpu_compute::ComputeDevice>> = {
        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        {
            match gpu_compute::vulkan::Context::new() {
                Ok(c) => {
                    let dev_arc: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
                        std::sync::Arc::new(c);
                    Some(dev_arc)
                }
                Err(err) => {
                    eprintln!("Vulkan unavailable in test_wave3d_train_remediation: {err}");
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

    let req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt,
        dataset_jsonl_path: Some(chat_ds),
        output_adapter_dir: tmp.path().join("out_sft_gpu"),
        job_dir: tmp.path().join("job_sft_gpu"),
        rank: LORA_RANK,
        alpha: LORA_ALPHA,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: 32,
        micro_batch_size: 2,
        steps: 3,
        learning_rate: 0.01,
        seed: 123,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile(2 * ONE_GIB_BYTES),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };

    // Exercise both crate-root `run_finetune_job_controlled_with_device` and `run_finetune_job_with_schedule_and_device`.
    let receipt_ctrl =
        run_finetune_job_controlled_with_device(&req, None, None, None, dev.as_ref())
            .expect("crate-root run_finetune_job_controlled_with_device must succeed");
    assert_eq!(receipt_ctrl.status, FinetuneJobStatus::Completed);
    assert_eq!(receipt_ctrl.completed_steps, 3);

    let mut sched_req = req;
    sched_req.output_adapter_dir = tmp.path().join("out_sched");
    sched_req.job_dir = tmp.path().join("job_sched");
    let sched = LrSchedule::LinearWarmupCosineDecay {
        peak_lr: 0.015,
        min_lr: 0.002,
        warmup_steps: 1,
        total_steps: 3,
    };
    let receipt_sched = run_finetune_job_with_schedule_and_device(
        &sched_req,
        sched,
        None,
        None,
        None,
        dev.as_ref(),
    )
    .expect("scheduled chat SFT finetune must succeed");
    assert_eq!(receipt_sched.status, FinetuneJobStatus::Completed);

    // Verify GPU weights are uploaded strictly ONCE across multi-step training!
    if let Some(ref gpu_dev) = dev {
        let dims = flm_train::backward::LoraModelDimensions::new(2, 64, 128, 64);
        let cfg = MultiTargetLoraConfig::new(dims, 4, 2.0);
        let mut gpu_tr = GpuLoraTrainer::new_seeded(cfg, 77).expect("init GpuLoraTrainer");
        let mut mom = LoraOptimizerMoments::new(&gpu_tr.adapters);
        let saved =
            flm_train::SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
                num_layers: 2,
                seq_len: 4,
                micro_batch_size: 1,
                hidden_size: 64,
                retained_bytes_cap: 256 * 1024,
            })
            .expect("saved arena");
        let mut tape = Tape::new(saved, flm_common::LayerIdx::new(0));
        for _ in 0..5 {
            gpu_tr
                .step_gpu(
                    gpu_dev,
                    &mut tape,
                    &[1, 4, 7, 10],
                    &[4, 7, 10, 13],
                    &mut mom,
                    LoraStepParams::with_lr(0.01),
                )
                .expect("step_gpu");
        }
        assert_eq!(
            gpu_tr.gpu_weight_upload_count(),
            1,
            "frozen 4-bit base weights and LoRA buffers must upload once and stay GPU-resident across all 5 steps"
        );
        assert!(gpu_tr.live_device_bytes() > 0);
    }
    drop(serial_guard);
}

#[test]
fn test_packed_batch_cross_segment_attention_isolation_and_masked_finite_diff() {
    let serial_guard = flm_testkit::gpu::serial_guard();
    let mask_plan = flm_train::SequenceMaskPlan {
        position_ids: vec![0, 1, 2, 0, 1, 2, 0, 0],
        segment_ids: vec![0, 0, 0, 1, 1, 1, 2, 2],
        valid_tokens: 6,
    };

    // 1. GpuLoraTrainer: changing Segment 1 or Padding tokens must produce ZERO change to Segment 0 loss/gradients!
    let dims = flm_train::backward::LoraModelDimensions::new(2, 64, 128, 64);
    let cfg = MultiTargetLoraConfig::new(dims, 4, 2.0).with_heads(4, 2);
    let mut gpu_tr = GpuLoraTrainer::new_seeded(cfg, 314).expect("init GpuLoraTrainer");
    let make_tape = |h: usize| {
        let saved =
            flm_train::SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
                num_layers: 2,
                seq_len: 8,
                micro_batch_size: 1,
                hidden_size: h,
                retained_bytes_cap: 512 * 1024,
            })
            .expect("saved arena");
        Tape::new(saved, flm_common::LayerIdx::new(0))
    };

    let tokens_a = [2_u32, 5, 8, 11, 14, 17, 0, 0];
    let tokens_b = [2_u32, 5, 8, 41, 47, 53, 61, 62];
    let seg0_only_labels = [
        5_i32,
        8,
        11,
        flm_train::SFT_IGNORE_INDEX,
        flm_train::SFT_IGNORE_INDEX,
        flm_train::SFT_IGNORE_INDEX,
        flm_train::SFT_IGNORE_INDEX,
        flm_train::SFT_IGNORE_INDEX,
    ];
    let mut tape_a = make_tape(64);
    let mut tape_b = make_tape(64);
    let (loss_cpu_a, grads_cpu_a, _) = gpu_tr
        .forward_and_backward_masked_cpu(&mut tape_a, &tokens_a, &seg0_only_labels, &mask_plan)
        .expect("masked cpu A");
    let (loss_cpu_b, grads_cpu_b, _) = gpu_tr
        .forward_and_backward_masked_cpu(&mut tape_b, &tokens_b, &seg0_only_labels, &mask_plan)
        .expect("masked cpu B");
    assert_eq!(
        loss_cpu_a.to_bits(),
        loss_cpu_b.to_bits(),
        "Segment 1 / padding perturbation leaked into Segment 0 CPU loss ({loss_cpu_a} vs {loss_cpu_b})"
    );
    for (ga, gb) in grads_cpu_a.iter().zip(&grads_cpu_b) {
        assert_eq!(ga.d_lora_a, gb.d_lora_a, "Segment 1 leaked into d_lora_a");
        assert_eq!(ga.d_lora_b, gb.d_lora_b, "Segment 1 leaked into d_lora_b");
    }

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => {
            let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(ctx);
            let (loss_dev_a, grads_dev_a, _) = gpu_tr
                .forward_and_backward_masked_gpu(
                    &dev,
                    &mut tape_a,
                    &tokens_a,
                    &seg0_only_labels,
                    &mask_plan,
                )
                .expect("masked gpu A");
            let (loss_dev_b, grads_dev_b, _) = gpu_tr
                .forward_and_backward_masked_gpu(
                    &dev,
                    &mut tape_b,
                    &tokens_b,
                    &seg0_only_labels,
                    &mask_plan,
                )
                .expect("masked gpu B");
            assert!(
                (loss_dev_a - loss_dev_b).abs() <= 1.0e-6,
                "Segment 1 leaked into Segment 0 GPU loss ({loss_dev_a} vs {loss_dev_b})"
            );
            for (ga, gb) in grads_dev_a.iter().zip(&grads_dev_b) {
                for (&va, &vb) in ga.d_lora_a.iter().zip(&gb.d_lora_a) {
                    assert!((va - vb).abs() <= 1.0e-6);
                }
                for (&va, &vb) in ga.d_lora_b.iter().zip(&gb.d_lora_b) {
                    assert!((va - vb).abs() <= 1.0e-6);
                }
            }
        }
        Err(err) => {
            assert!(!flm_testkit::require_gpu_env());
            eprintln!("Vulkan unavailable in packed attention isolation test: {err}");
        }
    }

    // Finite-difference check on packed 2-segment GpuLoraTrainer (supervising both segments):
    let both_seg_labels = [
        flm_train::SFT_IGNORE_INDEX,
        8_i32,
        11,
        flm_train::SFT_IGNORE_INDEX,
        17,
        21,
        flm_train::SFT_IGNORE_INDEX,
        flm_train::SFT_IGNORE_INDEX,
    ];
    let (_, mt_grads, _) = gpu_tr
        .forward_and_backward_masked_cpu(&mut tape_a, &tokens_a, &both_seg_labels, &mask_plan)
        .expect("mt packed bwd");
    let eps = flm_train::backward::DEFAULT_GRAD_CHECK_EPS;
    for ad_idx in [0_usize, 1, 2, 7, 9] {
        for p_idx in [0_usize, 3] {
            let orig = gpu_tr.adapters[ad_idx].lora_a[p_idx];
            gpu_tr.adapters[ad_idx].lora_a[p_idx] = orig + eps;
            let (lp, _, _) = gpu_tr
                .forward_and_backward_masked_cpu(
                    &mut tape_a,
                    &tokens_a,
                    &both_seg_labels,
                    &mask_plan,
                )
                .expect("lp");
            gpu_tr.adapters[ad_idx].lora_a[p_idx] = orig - eps;
            let (lm, _, _) = gpu_tr
                .forward_and_backward_masked_cpu(
                    &mut tape_a,
                    &tokens_a,
                    &both_seg_labels,
                    &mask_plan,
                )
                .expect("lm");
            gpu_tr.adapters[ad_idx].lora_a[p_idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = mt_grads[ad_idx].d_lora_a[p_idx];
            assert!(
                (ana - num).abs() <= flm_train::backward::GRAD_CHECK_MAX_ABS_TOLERANCE,
                "GpuLoraTrainer packed grad mismatch at adapter {ad_idx} param {p_idx}: ana={ana}, num={num}"
            );
        }
    }

    // 2. TinyCpuTrainer: reject OOB tokens in forward_hidden_states (zero `% v` wrap) AND match finite-diff on masked packed backward!
    let mut tiny = flm_train::TinyCpuTrainer::new_seeded(
        flm_train::TinyTrainConfig::new(2, 16, 32, 32, 4, 2.0),
        77,
    );
    let mut tiny_tape = make_tape(16);
    assert!(
        tiny.forward_hidden_states(&mut tiny_tape, &[1, 32, 2, 3, 4, 5, 0, 0], &mask_plan,)
            .is_err(),
        "TinyCpuTrainer::forward_hidden_states must reject OOB token_id == vocab_size without modulo wrapping"
    );

    let tiny_toks_a = [1_u32, 3, 5, 7, 9, 11, 0, 0];
    let tiny_toks_b = [1_u32, 3, 5, 21, 23, 25, 29, 30];
    let (t_loss_a, t_grads_a, _) = tiny
        .forward_and_backward_masked(&mut tiny_tape, &tiny_toks_a, &seg0_only_labels, &mask_plan)
        .expect("tiny masked A");
    let (t_loss_b, t_grads_b, _) = tiny
        .forward_and_backward_masked(&mut tiny_tape, &tiny_toks_b, &seg0_only_labels, &mask_plan)
        .expect("tiny masked B");
    assert_eq!(t_loss_a.to_bits(), t_loss_b.to_bits());
    for (ga, gb) in t_grads_a.iter().zip(&t_grads_b) {
        assert_eq!(ga.d_lora_a, gb.d_lora_a);
        assert_eq!(ga.d_lora_b, gb.d_lora_b);
    }

    let (_, tiny_grads, _) = tiny
        .forward_and_backward_masked(&mut tiny_tape, &tiny_toks_a, &both_seg_labels, &mask_plan)
        .expect("tiny packed bwd");
    let ce_cfg = flm_train::ChunkedCrossEntropyConfig::default();
    for (ad_idx, ana_grad) in tiny_grads.iter().enumerate() {
        for p_idx in [0_usize, 2, 5] {
            let orig = tiny.adapters[ad_idx].lora_a[p_idx];
            tiny.adapters[ad_idx].lora_a[p_idx] = orig + eps;
            let (_, rep_p) = tiny
                .forward_and_chunked_loss_with_tape(
                    &mut tiny_tape,
                    &tiny_toks_a,
                    &both_seg_labels,
                    &mask_plan,
                    ce_cfg,
                )
                .expect("tiny lp");
            tiny.adapters[ad_idx].lora_a[p_idx] = orig - eps;
            let (_, rep_m) = tiny
                .forward_and_chunked_loss_with_tape(
                    &mut tiny_tape,
                    &tiny_toks_a,
                    &both_seg_labels,
                    &mask_plan,
                    ce_cfg,
                )
                .expect("tiny lm");
            tiny.adapters[ad_idx].lora_a[p_idx] = orig;
            let num = (rep_p.loss - rep_m.loss) / (2.0 * eps);
            let ana = ana_grad.d_lora_a[p_idx];
            assert!(
                (ana - num).abs() <= flm_train::backward::GRAD_CHECK_MAX_ABS_TOLERANCE,
                "TinyCpuTrainer masked packed grad mismatch at adapter {ad_idx} param {p_idx}: ana={ana}, num={num}"
            );
        }
    }
    drop(serial_guard);
}

#[test]
fn test_corrupt_tokenizer_or_config_fails_loudly_and_sft_truncation_preserves_prompt_context() {
    // 1. Corrupt config.json or tokenizer.json on disk must fail loudly with JobError::Checkpoint
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_dir = tmp.path().join("corrupt_cfg_model");
    std::fs::create_dir_all(&model_dir).expect("mkdir");
    write_heterogeneous_base_checkpoint(&model_dir.join("model.safetensors"));
    std::fs::write(model_dir.join("config.json"), "{corrupt_json").expect("write corrupt config");
    let chat_ds = tmp.path().join("chat.jsonl");
    std::fs::write(
        &chat_ds,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello\"}]}\n",
    )
    .expect("write chat_ds");

    let base_req = FinetuneJobRequest {
        base_checkpoint_path: model_dir.clone(),
        dataset_jsonl_path: Some(chat_ds),
        output_adapter_dir: tmp.path().join("out_bad_cfg"),
        job_dir: tmp.path().join("job_bad_cfg"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned()],
        max_seq_len: 32,
        micro_batch_size: 1,
        steps: 1,
        learning_rate: 0.01,
        seed: 7,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile(0),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };
    assert!(
        matches!(
            run_finetune_job_controlled(&base_req, None, None, None),
            Err(JobError::Checkpoint(_))
        ),
        "malformed config.json on disk must fail loudly with JobError::Checkpoint"
    );

    // Fix config.json, then write malformed tokenizer.json -> must also fail loudly!
    std::fs::remove_file(model_dir.join("config.json")).expect("rm bad config");
    std::fs::write(model_dir.join("tokenizer.json"), "{broken_tokenizer_json")
        .expect("write bad tokenizer");
    let mut bad_tok_req = base_req;
    bad_tok_req.job_dir = tmp.path().join("job_bad_tok");
    assert!(
        matches!(
            run_finetune_job_controlled(&bad_tok_req, None, None, None),
            Err(JobError::Checkpoint(_))
        ),
        "malformed tokenizer.json on disk must fail loudly instead of falling back to default_bpe_tokenizer"
    );

    // 2. Small vocab_size = 4 checkpoint must reject token_id = 5 (no `.max(8)` inflation!)
    let tiny_v4_ckpt = tmp.path().join("base_v4.safetensors");
    let decl_v4 = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([4, 64]),
        )
        .expect("decl v4 embed"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            DType::F32,
            Shape::from([64, 64]),
        )
        .expect("decl v4 q"),
    ];
    let mut w_v4 = AtomicFileSafeTensorsWriter::create(&tiny_v4_ckpt, decl_v4, BTreeMap::new())
        .expect("create v4");
    w_v4.write_tensor("model.embed_tokens.weight", &vec![0_u8; 4 * 64 * 4])
        .expect("write emb");
    w_v4.write_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        &vec![0_u8; 64 * 64 * 4],
    )
    .expect("write q");
    w_v4.finish().expect("finish v4");
    let v4_ds = tmp.path().join("v4_oob.jsonl");
    std::fs::write(&v4_ds, "{\"input_ids\":[0,1,5],\"labels\":[1,2,3]}\n").expect("write v4_ds");
    let mut v4_req = bad_tok_req;
    v4_req.base_checkpoint_path = tiny_v4_ckpt;
    v4_req.dataset_jsonl_path = Some(v4_ds);
    v4_req.job_dir = tmp.path().join("job_v4");
    assert!(
        matches!(
            run_finetune_job_controlled(&v4_req, None, None, None),
            Err(JobError::Dataset(_))
        ),
        "vocab_size=4 checkpoint must reject token_id=5 without .max(8) inflation"
    );

    // 3. Empty assistant turn rejected, and long conversation truncation preserves user prompt context!
    let tok = flm_train::student::default_bpe_tokenizer();
    let tpl = flm_tokenizer::ChatTemplate::new().with_thinking(flm_tokenizer::ThinkingOption::Off);
    let empty_asst = flm_train::JsonlSftExample {
        messages: vec![
            flm_train::JsonlChatTurn {
                role: "user".to_owned(),
                content: "question".to_owned(),
            },
            flm_train::JsonlChatTurn {
                role: "assistant".to_owned(),
                content: "   ".to_owned(),
            },
        ],
    };
    assert!(
        flm_train::tokenize_sft_example_with_template(&empty_asst, &tpl, &tok, 64).is_err(),
        "empty/whitespace assistant turn must be rejected"
    );

    let long_ex = flm_train::JsonlSftExample {
        messages: vec![
            flm_train::JsonlChatTurn {
                role: "user".to_owned(),
                content: "Context alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron.".to_owned(),
            },
            flm_train::JsonlChatTurn {
                role: "assistant".to_owned(),
                content: "Answer one two three four five six seven eight nine ten eleven twelve thirteen fourteen.".to_owned(),
            },
        ],
    };
    let seq = flm_train::tokenize_sft_example_with_template(&long_ex, &tpl, &tok, 24)
        .expect("long conversation truncates cleanly around assistant boundary");
    assert_eq!(seq.labels.len(), 24);
    assert_eq!(
        seq.labels[0],
        flm_train::SFT_IGNORE_INDEX,
        "truncated window must preserve masked user prompt context before first assistant token"
    );
    assert!(
        seq.labels.iter().any(|&l| l != flm_train::SFT_IGNORE_INDEX),
        "truncated window must include supervised assistant completion tokens"
    );
}

#[test]
fn test_vproj_routes_to_mt_runner_normalized_peft_config_non64_shapes_and_lr_schedule() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. LrSchedule::lr_at_step: step >= total_steps returns min_lr BEFORE warmup branch
    for sched in [
        LrSchedule::LinearWarmupCosineDecay {
            peak_lr: 0.01,
            min_lr: 0.001,
            warmup_steps: 10,
            total_steps: 4,
        },
        LrSchedule::LinearWarmupLinearDecay {
            peak_lr: 0.01,
            min_lr: 0.001,
            warmup_steps: 10,
            total_steps: 4,
        },
    ] {
        assert!((sched.lr_at_step(4) - 0.001).abs() <= 1.0e-7);
        assert!((sched.lr_at_step(7) - 0.001).abs() <= 1.0e-7);
    }
    let zero_total = LrSchedule::LinearWarmupCosineDecay {
        peak_lr: 0.01,
        min_lr: 0.0005,
        warmup_steps: 5,
        total_steps: 0,
    };
    assert!((zero_total.lr_at_step(0) - 0.0005).abs() <= 1.0e-7);

    // 2. Zero-weight GQA checkpoint (`hidden_size = 48, kv_dim = 24, inter = 96` — non-multiples of 64!)
    //    with duplicate/qualified `["self_attn.q_proj", "q_proj", "self_attn.v_proj"]` must:
    //    - route to MtRunner (NEVER exporting mlp.down_proj as self_attn.v_proj),
    //    - export v_proj lora_B with out_features == 24 (`kv_dim`),
    //    - normalize adapter_config.json target_modules to `["q_proj", "v_proj"]` with zero `.tmp` leftovers,
    //    - reject a checkpoint whose tensor has rounded `[64, 64]` instead of real `[48, 48]`.
    let non64_ckpt = tmp.path().join("non64_gqa.safetensors");
    let decl = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([32, 48]),
        )
        .expect("emb"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            DType::F32,
            Shape::from([48, 48]),
        )
        .expect("q"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.k_proj.weight".to_owned(),
            DType::F32,
            Shape::from([24, 48]),
        )
        .expect("k"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.v_proj.weight".to_owned(),
            DType::F32,
            Shape::from([24, 48]),
        )
        .expect("v"),
        DeclaredTensor::new(
            "model.layers.0.mlp.gate_proj.weight".to_owned(),
            DType::F32,
            Shape::from([96, 48]),
        )
        .expect("gate"),
    ];
    let mut wr =
        AtomicFileSafeTensorsWriter::create(&non64_ckpt, decl, BTreeMap::new()).expect("wr");
    wr.write_tensor("model.embed_tokens.weight", &vec![0_u8; 32 * 48 * 4])
        .expect("w emb");
    wr.write_tensor(
        "model.layers.0.self_attn.q_proj.weight",
        &vec![0_u8; 48 * 48 * 4],
    )
    .expect("w q");
    wr.write_tensor(
        "model.layers.0.self_attn.k_proj.weight",
        &vec![0_u8; 24 * 48 * 4],
    )
    .expect("w k");
    wr.write_tensor(
        "model.layers.0.self_attn.v_proj.weight",
        &vec![0_u8; 24 * 48 * 4],
    )
    .expect("w v");
    wr.write_tensor(
        "model.layers.0.mlp.gate_proj.weight",
        &vec![0_u8; 96 * 48 * 4],
    )
    .expect("w gate");
    wr.finish().expect("finish non64");

    let ds_path = tmp.path().join("ds.jsonl");
    std::fs::write(&ds_path, "{\"input_ids\":[1,2,3,4],\"labels\":[2,3,4,5]}\n").expect("ds");

    let out_dir = tmp.path().join("out_non64");
    let job_dir = tmp.path().join("job_non64");
    let req = FinetuneJobRequest {
        base_checkpoint_path: non64_ckpt,
        dataset_jsonl_path: Some(ds_path),
        output_adapter_dir: out_dir.clone(),
        job_dir: job_dir.clone(),
        rank: 4,
        alpha: 8.0,
        target_modules: vec![
            "self_attn.q_proj".to_owned(),
            "q_proj".to_owned(),
            "self_attn.v_proj".to_owned(),
        ],
        max_seq_len: 16,
        micro_batch_size: 2,
        steps: 2,
        learning_rate: 0.01,
        seed: 55,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile(0),
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    };
    let rec = run_finetune_job_controlled(&req, None, None, None).expect("non64 GQA finetune");
    assert_eq!(rec.status, FinetuneJobStatus::Completed);

    let bundle = LoadedAdapterBundle::load(&out_dir).expect("load non64 PEFT bundle");
    let cfg = bundle.config.expect("adapter_config.json present");
    assert_eq!(
        cfg.target_modules,
        vec!["q_proj".to_owned(), "v_proj".to_owned()],
        "adapter_config.json must store deduplicated normalized short target_modules"
    );
    let v_delta = bundle
        .deltas
        .get("model.layers.0.self_attn.v_proj")
        .expect("v_proj delta");
    assert_eq!(
        (v_delta.in_features, v_delta.out_features, v_delta.rank),
        (48, 24, 4),
        "v_proj PEFT delta must have GQA (in=48, out=24), never TinyRunner mlp.down_proj!"
    );
    assert!(!out_dir.join("adapter_config.json.tmp").exists());
    assert!(!job_dir.join("step_checkpoint.json.tmp").exists());
    assert!(!job_dir.join("durable_ledger.json.tmp").exists());

    // Mismatched rounded [64, 64] tensor on a real hidden_size=48 checkpoint must be rejected!
    let bad_rounded_dir = tmp.path().join("bad_rounded_dir");
    std::fs::create_dir_all(&bad_rounded_dir).expect("mkdir");
    std::fs::write(
        bad_rounded_dir.join("config.json"),
        r#"{"hidden_size":48,"intermediate_size":96,"vocab_size":32,"num_hidden_layers":1}"#,
    )
    .expect("write config.json");
    let bad_st_path = bad_rounded_dir.join("model.safetensors");
    let bad_decl = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([32, 48]),
        )
        .expect("emb"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            DType::F32,
            Shape::from([64, 64]),
        )
        .expect("wrong rounded q"),
    ];
    let mut bad_wr =
        AtomicFileSafeTensorsWriter::create(&bad_st_path, bad_decl, BTreeMap::new()).expect("bwr");
    bad_wr
        .write_tensor("model.embed_tokens.weight", &vec![0_u8; 32 * 48 * 4])
        .expect("w emb");
    bad_wr
        .write_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            &vec![0_u8; 64 * 64 * 4],
        )
        .expect("w bad q");
    bad_wr.finish().expect("finish bad");

    let mut bad_req = req;
    bad_req.base_checkpoint_path = bad_rounded_dir;
    bad_req.job_dir = tmp.path().join("job_bad_rounded");
    bad_req.output_adapter_dir = tmp.path().join("out_bad_rounded");
    assert!(
        matches!(
            run_finetune_job_controlled(&bad_req, None, None, None),
            Err(JobError::Checkpoint(_))
        ),
        "rounded [64, 64] tensor on a real hidden_size=48 checkpoint must fail with JobError::Checkpoint"
    );
}
