// verification-level: V5
//! Integration tests verifying multi-architecture `QLoRA` wiring (`KDA`, `MLA`, `GQA+SigmoidQGate`,
//! `SparseMoe`, `GeGLU`, `M-RoPE`, `tie_word_embeddings`, sharded `model.safetensors.index.json`
//! provenance, and `max_scratch_bytes` disk-write skip) plus fail-loud OOB token rejection across
//! `eval`, `adapter`, `moe_lomo_trainer`, `trajectory_curator`, and `OptDataset`.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, Shape,
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_train::{
    FinetuneJobRequest, FinetuneJobStatus, JobError, JobResourceLimits, LoadedAdapterBundle,
    PEFT_ADAPTER_WEIGHTS_FILENAME, TokenBinHeader, TokenBinRecord, TokenBinWriter,
    evaluate_streaming_ppl_and_kl,
    finetune::{STEP_CHECKPOINT_FILENAME, run_finetune_job_controlled_with_device},
    moe_lomo_trainer::{ParamFilterMode, StreamedMoeTrainer},
    student::{OptDataset, OptDatasetConfig, default_bpe_tokenizer_for_vocab},
    trainer::{ALL_LORA_PROJECTION_TARGETS, TinyCpuTrainer, TinyTrainConfig},
    trajectory_curator::forward_and_backward_masked_sft,
};

const ONE_GIB: u64 = 1024 * 1024 * 1024;

fn write_sharded_multiarch_checkpoint(dir: &Path, shard_bias: f32) {
    std::fs::create_dir_all(dir).expect("create ckpt dir");
    let config_json = r#"{
  "model_type": "edge0_hybrid",
  "hidden_size": 64,
  "intermediate_size": 128,
  "vocab_size": 64,
  "num_hidden_layers": 3,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "tie_word_embeddings": true,
  "hidden_act": "gelu_pytorch_tanh",
  "layer_types": ["linear_attention", "mla", "full_attention"],
  "kv_lora_rank": 16,
  "qk_rope_head_dim": 16,
  "v_head_dim": 16,
  "attn_output_gate": true,
  "gate_rank": 8,
  "num_experts": 2,
  "num_experts_per_tok": 1,
  "first_k_dense_replace": 1,
  "mrope_section": [4, 2, 2],
  "mrope_grid_width": 4
}"#;
    std::fs::write(dir.join("config.json"), config_json).expect("write config.json");

    let (v, h) = (64_usize, 64_usize);
    let embed_bytes: Vec<u8> = (0..v * h)
        .flat_map(|i| {
            let base = (f32::from(u16::try_from(i % 17).expect("mod 17 fits u16")) - 8.0) * 0.03
                + shard_bias;
            base.to_le_bytes()
        })
        .collect();
    let norm_bytes: Vec<u8> = (0..h).flat_map(|_idx| 1.0_f32.to_le_bytes()).collect();

    // Intentionally omit lm_head.weight to exercise tie_word_embeddings = true.
    let shard_name = "model-00001-of-00001.safetensors";
    let shard_path = dir.join(shard_name);
    let decls = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([v, h]),
        )
        .expect("decl embed"),
        DeclaredTensor::new("model.norm.weight".to_owned(), DType::F32, Shape::from([h]))
            .expect("decl norm"),
    ];
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&shard_path, decls, BTreeMap::new()).expect("writer");
    writer
        .write_tensor("model.embed_tokens.weight", &embed_bytes)
        .expect("write embed");
    writer
        .write_tensor("model.norm.weight", &norm_bytes)
        .expect("write norm");
    writer.finish().expect("finish shard");

    let index_json = format!(
        r#"{{"metadata":{{"total_size":16640}},"weight_map":{{"model.embed_tokens.weight":"{shard_name}","model.norm.weight":"{shard_name}"}}}}"#
    );
    std::fs::write(dir.join("model.safetensors.index.json"), index_json).expect("write index.json");
}

fn build_finetune_request(
    root: &Path,
    ckpt_dir: &Path,
    dataset_path: &Path,
    tag: &str,
) -> FinetuneJobRequest {
    let memory = MemoryProfile {
        total_ram_bytes: 4 * ONE_GIB,
        available_budget_bytes: 2 * ONE_GIB,
        device_local_budget_bytes: 0,
        pressure: MemoryPressure::Normal,
        architecture: MemoryArchitecture::Unified,
        reclaimable_breakdown: None,
    };
    FinetuneJobRequest {
        base_checkpoint_path: ckpt_dir.to_path_buf(),
        dataset_jsonl_path: Some(dataset_path.to_path_buf()),
        output_adapter_dir: root.join(format!("out_{tag}")),
        job_dir: root.join(format!("job_{tag}")),
        rank: 4,
        alpha: 8.0,
        target_modules: ALL_LORA_PROJECTION_TARGETS
            .iter()
            .map(|t| t.as_str().to_owned())
            .collect(),
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 3,
        learning_rate: 0.005,
        seed: 77,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: DeviceProfile {
            memory,
            ..DeviceProfile::default()
        },
        available_scratch_disk_bytes: ONE_GIB,
    }
}

#[test]
fn test_multiarch_qlora_sharded_sha256_tie_embeddings_and_scratch_cap_skip() {
    let _serial = flm_testkit::gpu::serial_guard();
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();

    let ds_path = root.join("train.jsonl");
    std::fs::write(&ds_path, "{\"input_ids\":[1,3,5,7],\"labels\":[3,5,7,9]}\n")
        .expect("write dataset");

    let ckpt_a = root.join("ckpt_multiarch");
    write_sharded_multiarch_checkpoint(&ckpt_a, 0.0);

    let req_a = build_finetune_request(root, &ckpt_a, &ds_path, "a");
    let receipt_a = run_finetune_job_controlled_with_device(&req_a, None, None, None, None)
        .expect("multi-arch QLoRA finetune run A succeeds");
    assert_eq!(receipt_a.status, FinetuneJobStatus::Completed);
    assert_eq!(receipt_a.completed_steps, 3);
    assert!(receipt_a.final_loss.is_finite());

    let bundle_a = LoadedAdapterBundle::load(&req_a.output_adapter_dir).expect("load bundle A");
    assert!(
        req_a
            .output_adapter_dir
            .join(PEFT_ADAPTER_WEIGHTS_FILENAME)
            .is_file()
    );
    let sha_a = bundle_a
        .config
        .and_then(|c| c.base_digest_sha256)
        .expect("base_digest_sha256 A");

    // Mutate only the referenced shard weights (leaving model.safetensors.index.json byte-identical)
    // and verify base_checkpoint_sha256 changes.
    write_sharded_multiarch_checkpoint(&ckpt_a, 0.125);
    let req_b = build_finetune_request(root, &ckpt_a, &ds_path, "b");
    let _receipt_b = run_finetune_job_controlled_with_device(&req_b, None, None, None, None)
        .expect("multi-arch QLoRA finetune run B succeeds");
    let sha_b = LoadedAdapterBundle::load(&req_b.output_adapter_dir)
        .expect("load bundle B")
        .config
        .and_then(|c| c.base_digest_sha256)
        .expect("base_digest_sha256 B");
    assert_ne!(
        sha_a, sha_b,
        "modifying referenced safetensors shard must change base_digest_sha256"
    );

    // Exceeding max_scratch_bytes must fail with ResourceCapExceeded WITHOUT writing step_checkpoint.json.
    let mut req_cap = build_finetune_request(root, &ckpt_a, &ds_path, "disk_cap");
    req_cap.resource_limits = Some(JobResourceLimits {
        max_host_bytes: ONE_GIB,
        max_device_bytes: ONE_GIB,
        max_scratch_bytes: 32,
    });
    let cap_err = run_finetune_job_controlled_with_device(&req_cap, None, None, None, None)
        .expect_err("tiny scratch cap must trigger ResourceCapExceeded");
    match cap_err {
        JobError::ResourceCapExceeded {
            checkpoint_path, ..
        } => {
            assert_eq!(
                checkpoint_path,
                req_cap.job_dir.join(STEP_CHECKPOINT_FILENAME)
            );
            assert!(
                !checkpoint_path.exists(),
                "checkpoint disk write must be skipped when max_scratch_bytes is exceeded"
            );
        }
        other => panic!("expected ResourceCapExceeded, got {other:?}"),
    }
}

#[test]
fn test_fail_loud_oob_token_rejection_and_byte_level_vocab256_dataset() {
    let mut tiny = TinyCpuTrainer::new_seeded(TinyTrainConfig::new(2, 64, 64, 32, 4, 2.0), 9);

    // 1. Streaming eval rejects OOB input and target tokens instead of % vocab_size wrapping.
    assert!(evaluate_streaming_ppl_and_kl(&mut tiny, None, &[1, 2, 32]).is_err());
    assert!(evaluate_streaming_ppl_and_kl(&mut tiny, None, &[99, 2, 3]).is_err());

    // 2. Trajectory curator SFT rejects OOB input and supervised target tokens, while ignoring masked targets.
    assert!(forward_and_backward_masked_sft(&tiny, &[99, 1], &[1, 2], &[0, 1]).is_err());
    assert!(forward_and_backward_masked_sft(&tiny, &[1, 2], &[2, 99], &[0, 1]).is_err());
    assert!(forward_and_backward_masked_sft(&tiny, &[1, 2], &[999, 3], &[0, 1]).is_ok());

    // 3. StreamedMoeTrainer rejects OOB tokens/targets cleanly.
    let mut moe =
        StreamedMoeTrainer::new_seeded(1, 16, 2, 1, 16, (2, 1.0), 42).expect("moe trainer");
    let oob_in_err = moe
        .step_micro_batch(
            &[1, 16],
            &[2, 3],
            ParamFilterMode::SparseActiveExpertLora,
            0.01,
        )
        .expect_err("OOB input token must fail");
    assert_ne!(oob_in_err, "");
    let oob_tgt_err = moe
        .step_micro_batch(
            &[1, 2],
            &[2, 16],
            ParamFilterMode::SparseActiveExpertLora,
            0.01,
        )
        .expect_err("OOB target token must fail");
    assert_ne!(oob_tgt_err, "");

    // 4. default_bpe_tokenizer_for_vocab(256) emits pure byte-level IDs < 256 without modulo wrapping.
    let tok_256 = default_bpe_tokenizer_for_vocab(256);
    let ids = flm_tokenizer::Tokenizer::encode(
        &tok_256,
        "the quick brown fox jumps over the lazy dog",
        false,
    )
    .expect("encode byte-level 256");
    assert_ne!(ids.len(), 0);
    assert!(ids.iter().all(|&id| id < 256));
    let ds_256 = OptDataset::from_text(
        "the training pipeline validates strict token bounds",
        256,
        OptDatasetConfig::default(),
    )
    .expect("vocab=256 OptDataset");
    assert!(ds_256.train_windows.iter().flatten().all(|&id| id < 256));

    // 5. OptDataset::from_path rejects OOB TokenBinDataset IDs and skips config.json / binary files in dirs.
    let tmp = tempfile::tempdir().expect("tempdir");
    let bin_path = tmp.path().join("oob.tokbin");
    let mut bin_writer = TokenBinWriter::create(
        &bin_path,
        TokenBinHeader {
            num_records: 1,
            tokens_per_record: 5,
            features_per_record: 0,
            labels_per_record: 0,
        },
    )
    .expect("create tokbin");
    bin_writer
        .write_record(&TokenBinRecord {
            token_ids: vec![1, 2, 3, 64, 5],
            features: Vec::new(),
            labels: Vec::new(),
        })
        .expect("write oob record");
    bin_writer.finish().expect("finish tokbin");
    assert!(matches!(
        OptDataset::from_path(&bin_path, 64, OptDatasetConfig::default()),
        Err(JobError::Dataset(_))
    ));

    let corpus_dir = tmp.path().join("corpus");
    std::fs::create_dir_all(&corpus_dir).expect("corpus dir");
    std::fs::write(corpus_dir.join("config.json"), r#"{"vocab_size":256}"#).expect("config");
    std::fs::write(
        corpus_dir.join("weights.safetensors"),
        [0xFF_u8, 0x00, 0xFE],
    )
    .expect("bin");
    std::fs::write(corpus_dir.join("02_part.txt"), "world of rust").expect("02");
    std::fs::write(corpus_dir.join("01_part.txt"), "hello clean ").expect("01");
    let dir_ds = OptDataset::from_path(&corpus_dir, 256, OptDatasetConfig::default())
        .expect("directory corpus skips config.json & binary files");
    assert!(dir_ds.total_tokens >= 8);
}
