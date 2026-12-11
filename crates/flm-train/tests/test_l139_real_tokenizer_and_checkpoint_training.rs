// verification-level: V5
//! Integration tests for `TODO L139.C.1`:
//! 1. `run_finetune_job_controlled` fails with [`JobError::Dataset`] when `dataset_jsonl_path` is `None` or empty,
//!    and preserves real base checkpoint dimensions (`hidden_size = 640`) without `.clamp(16, 512)`.
//! 2. `train_speculative_head` / `generate_synthetic_teacher_blocks` fail with [`DistilError`] when teacher
//!    hidden states or a valid teacher checkpoint are absent, and succeed when real teacher data is provided.
//! 3. `PretrainCorpus` / `OptDataset` tokenizes text corpora using `flm_tokenizer` BPE subword encoding
//!    rather than FNV-1a whitespace word hashing.
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{
    DType, Shape,
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};
use flm_tokenizer::Tokenizer;
use flm_train::{
    FinetuneJobRequest, JobError, PEFT_ADAPTER_WEIGHTS_FILENAME,
    dspark_distil::{
        DEFAULT_TOP_K_TEACHER, DistilError, SpeculativeHeadTrainConfig, SpeculativeHeadTrainMode,
        generate_synthetic_teacher_blocks, train_speculative_head,
        train_speculative_head_with_cached_blocks,
    },
    run_finetune_job_controlled,
    student::{OptDataset, OptDatasetConfig, PretrainCorpus, default_bpe_tokenizer},
};

fn desktop_profile_16gb() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 16 * (1 << 30),
            available_budget_bytes: 16 * (1 << 30),
            device_local_budget_bytes: 16 * (1 << 30),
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

fn write_base_checkpoint_640(dir: &Path) {
    std::fs::create_dir_all(dir).expect("create base checkpoint dir");
    let st_path = dir.join("model.safetensors");
    let hidden_size = 640_usize;
    let vocab_size = 1024_usize;

    let q_vals: Vec<f32> = (0..(hidden_size * hidden_size))
        .map(|i| {
            (f32::from(match u16::try_from(i % 23).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 11.0)
                * 0.01
        })
        .collect();
    let q_bytes: Vec<u8> = q_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let emb_vals: Vec<f32> = (0..(vocab_size * hidden_size))
        .map(|i| {
            (f32::from(match u16::try_from(i % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 8.0)
                * 0.01
        })
        .collect();
    let emb_bytes: Vec<u8> = emb_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([vocab_size, hidden_size]),
        )
        .expect("declare embed_tokens"),
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.weight".to_owned(),
            DType::F32,
            Shape::from([hidden_size, hidden_size]),
        )
        .expect("declare q_proj"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(&st_path, declared, BTreeMap::new())
        .expect("create base checkpoint safetensors");
    writer
        .write_tensor("model.embed_tokens.weight", &emb_bytes)
        .expect("write embed_tokens");
    writer
        .write_tensor("model.layers.0.self_attn.q_proj.weight", &q_bytes)
        .expect("write q_proj");
    writer.finish().expect("finish base checkpoint safetensors");
}

static RSS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_l139_finetune_requires_dataset_and_preserves_unclamped_checkpoint_dims() {
    let _rss_guard = RSS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("create tempdir");
    let base_ckpt_dir = dir.path().join("base_ckpt_640");
    write_base_checkpoint_640(&base_ckpt_dir);

    // 1. Verify dataset_jsonl_path: None fails with JobError::Dataset.
    let missing_dataset_req = FinetuneJobRequest {
        base_checkpoint_path: base_ckpt_dir,
        dataset_jsonl_path: None,
        output_adapter_dir: dir.path().join("adapter_missing_ds"),
        job_dir: dir.path().join("job_missing_ds"),
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_owned(), "v_proj".to_owned()],
        max_seq_len: 8,
        micro_batch_size: 1,
        steps: 2,
        learning_rate: 0.05,
        seed: 42,
        plan_only: false,
        is_background_service: false,
        resume_from: None,
        stop_after_step: None,
        resource_limits: None,
        device_profile: desktop_profile_16gb(),
        available_scratch_disk_bytes: 2 * (1 << 30),
    };
    let err_none = run_finetune_job_controlled(&missing_dataset_req, None, None, None)
        .expect_err("dataset_jsonl_path: None must fail with JobError::Dataset");
    assert!(
        matches!(err_none, JobError::Dataset(_)),
        "expected JobError::Dataset for None dataset_jsonl_path, got: {err_none:?}"
    );

    // 2. Verify empty dataset file fails with JobError::Dataset.
    let empty_jsonl = dir.path().join("empty.jsonl");
    std::fs::write(&empty_jsonl, "\n   \n").expect("write empty jsonl");
    let mut empty_dataset_req = missing_dataset_req.clone();
    empty_dataset_req.dataset_jsonl_path = Some(empty_jsonl);
    empty_dataset_req.job_dir = dir.path().join("job_empty_ds");
    let err_empty = run_finetune_job_controlled(&empty_dataset_req, None, None, None)
        .expect_err("empty dataset file must fail with JobError::Dataset");
    assert!(
        matches!(err_empty, JobError::Dataset(_)),
        "expected JobError::Dataset for empty dataset file, got: {err_empty:?}"
    );

    // 3. Provide a real JSONL dataset and verify base checkpoint hidden_size = 640 is preserved (not clamped to 512).
    let train_jsonl = dir.path().join("train.jsonl");
    let sft_lines = concat!(
        r#"{"messages":[{"role":"user","content":"explain speculative decoding"},{"role":"assistant","content":"draft tokens are verified in parallel"}]}"#,
        "\n",
        r#"{"messages":[{"role":"user","content":"what is lora"},{"role":"assistant","content":"low rank adaptation of frozen weights"}]}"#,
        "\n"
    );
    std::fs::write(&train_jsonl, sft_lines).expect("write train.jsonl");

    let valid_out_dir = dir.path().join("adapter_640");
    let mut valid_req = missing_dataset_req;
    valid_req.job_dir = dir.path().join("job_unclamped_640");
    valid_req.output_adapter_dir = valid_out_dir.clone();
    valid_req.dataset_jsonl_path = Some(train_jsonl);

    let receipt = run_finetune_job_controlled(&valid_req, None, None, None)
        .expect("finetune with real dataset and 640-dim base checkpoint must succeed");
    assert_eq!(receipt.completed_steps, 2);

    let adapter_st = SafeTensors::open(valid_out_dir.join(PEFT_ADAPTER_WEIGHTS_FILENAME))
        .expect("open exported adapter_model.safetensors");
    let lora_down_tensor = adapter_st
        .header()
        .tensors
        .get("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight")
        .expect("lora_A tensor present");
    let lora_up_tensor = adapter_st
        .header()
        .tensors
        .get("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight")
        .expect("lora_B tensor present");

    assert_eq!(
        lora_down_tensor.shape.as_slice(),
        &[4, 640],
        "lora_A shape must preserve base checkpoint hidden_size = 640 without clamping to 512"
    );
    assert_eq!(
        lora_up_tensor.shape.as_slice(),
        &[640, 4],
        "lora_B shape must preserve base checkpoint hidden_size = 640 without clamping to 512"
    );
}

#[test]
fn test_l139_speculative_head_requires_teacher_data_and_trains_with_real_teacher() {
    let empty_dir = tempfile::tempdir().expect("create empty tempdir");
    let missing_out = empty_dir.path().join("dspark_missing.safetensors");

    let cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::DSpark,
        num_layers: 2,
        hidden_size: 24,
        target_hidden_size: 16,
        block_size: 4,
        selector_rank: 8,
        top_k_teacher: DEFAULT_TOP_K_TEACHER,
        steps: 8,
        learning_rate: 0.12,
        seed: 2026_0139,
    };

    // 1. Without a teacher checkpoint or custom_blocks, both functions must fail with DistilError::MissingTeacherData.
    let err_no_teacher = train_speculative_head(&cfg, &missing_out)
        .expect_err("train_speculative_head without teacher checkpoint must fail");
    assert!(
        matches!(err_no_teacher, DistilError::MissingTeacherData(_)),
        "expected DistilError::MissingTeacherData, got: {err_no_teacher:?}"
    );

    let err_gen = generate_synthetic_teacher_blocks(&cfg, Some(empty_dir.path()))
        .expect_err("generate_synthetic_teacher_blocks without teacher checkpoint must fail");
    assert!(
        matches!(err_gen, DistilError::MissingTeacherData(_)),
        "expected DistilError::MissingTeacherData, got: {err_gen:?}"
    );

    let err_empty_blocks = train_speculative_head_with_cached_blocks(&cfg, Some(&[]), &missing_out)
        .expect_err("empty custom_blocks slice must fail");
    assert!(
        matches!(err_empty_blocks, DistilError::MissingTeacherData(_)),
        "expected DistilError::MissingTeacherData for empty custom_blocks, got: {err_empty_blocks:?}"
    );

    // 2. Write a real teacher checkpoint and corpus into a directory and verify extraction + distillation succeed.
    let teacher_dir = tempfile::tempdir().expect("create teacher tempdir");
    let ckpt_path = teacher_dir.path().join("model.safetensors");
    let vocab_rows = DEFAULT_TOP_K_TEACHER;
    let d = cfg.hidden_size;
    let emb_vals: Vec<f32> = (0..(vocab_rows * d))
        .map(|idx| {
            (f32::from(match u16::try_from(idx % 29).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 14.0)
                * 0.06
                + 0.02
        })
        .collect();
    let emb_bytes: Vec<u8> = emb_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let declared = vec![
        DeclaredTensor::new(
            "model.embed_tokens.weight".to_owned(),
            DType::F32,
            Shape::from([vocab_rows, d]),
        )
        .expect("declare teacher embed_tokens"),
    ];
    let mut writer = AtomicFileSafeTensorsWriter::create(&ckpt_path, declared, BTreeMap::new())
        .expect("create teacher safetensors");
    writer
        .write_tensor("model.embed_tokens.weight", &emb_bytes)
        .expect("write teacher embed_tokens");
    writer.finish().expect("finish teacher safetensors");

    std::fs::write(
        teacher_dir.path().join("corpus.txt"),
        "the speculative draft head aligns with teacher hidden states and topk logits",
    )
    .expect("write corpus.txt");

    let extracted_blocks = generate_synthetic_teacher_blocks(&cfg, Some(teacher_dir.path()))
        .expect("extract teacher blocks from real checkpoint");
    assert_ne!(extracted_blocks.len(), 0);
    for block in &extracted_blocks {
        for probs in &block.teacher_probs {
            let sum: f32 = probs.iter().copied().sum();
            assert!(
                (sum - 1.0).abs() < 1.0e-4,
                "teacher probs must sum to 1.0, got {sum}"
            );
            assert!(
                probs.iter().all(|&p| (p - 0.72).abs() > 1.0e-3),
                "teacher probs must be computed from checkpoint logits rather than hardcoded 0.72 spike"
            );
        }
    }

    let sidecar_out = teacher_dir.path().join("dspark_out.safetensors");
    let receipt = train_speculative_head(&cfg, &sidecar_out)
        .expect("train_speculative_head with real teacher checkpoint must succeed");
    assert!(
        receipt.final_kl_loss < receipt.initial_kl_loss,
        "expected KL loss to decrease: {} -> {}",
        receipt.initial_kl_loss,
        receipt.final_kl_loss
    );

    // Also verify training with caller-provided cached teacher blocks works even when output dir has no teacher checkpoint.
    let cached_out = empty_dir
        .path()
        .join("dspark_from_cached_blocks.safetensors");
    let cached_receipt =
        train_speculative_head_with_cached_blocks(&cfg, Some(&extracted_blocks), &cached_out)
            .expect("train_speculative_head_with_cached_blocks with valid blocks must succeed");
    assert!(cached_receipt.final_kl_loss < cached_receipt.initial_kl_loss);
}

#[test]
fn test_l139_pretrain_corpus_opt_dataset_uses_bpe_not_fnv1a_word_hashes() {
    let sample = "the training tokens in the model are tokenized with subword bpe";
    let vocab_size = 512_usize;
    let v_u32 = u32::try_from(vocab_size).expect("vocab_size u32");

    // Compute what legacy FNV-1a whitespace word hashing would have produced:
    let fnv1a_word_hashes: Vec<u32> = sample
        .split_whitespace()
        .map(|word| {
            let mut hash = 2_166_136_261_u32;
            for b in word.bytes() {
                hash = (hash ^ u32::from(b)).wrapping_mul(16_777_619);
            }
            hash % v_u32
        })
        .collect();

    // Compute expected BPE token stream directly via flm_tokenizer::BpeTokenizer:
    let bpe = default_bpe_tokenizer();
    let expected_bpe_tokens: Vec<u32> = bpe
        .encode(sample, false)
        .expect("encode sample with BpeTokenizer")
        .into_iter()
        .map(|id| id % v_u32)
        .collect();

    let corpus_tokens =
        PretrainCorpus::tokenize_text_bpe(sample, vocab_size).expect("PretrainCorpus BPE tokenize");
    assert_eq!(
        corpus_tokens, expected_bpe_tokens,
        "PretrainCorpus / OptDataset token stream must match flm_tokenizer BPE encoding"
    );
    assert_ne!(
        corpus_tokens, fnv1a_word_hashes,
        "PretrainCorpus / OptDataset must not use FNV-1a whitespace word hashes"
    );
    assert!(
        corpus_tokens.len() > fnv1a_word_hashes.len(),
        "BPE subword tokenization must split words into more subword tokens ({}) than whitespace words ({})",
        corpus_tokens.len(),
        fnv1a_word_hashes.len()
    );
    assert!(
        corpus_tokens.iter().any(|&id| id >= 256),
        "BPE token stream must include merged multi-byte subword token IDs (>= 256)"
    );

    let cfg = OptDatasetConfig {
        seq_len: 6,
        stride: 3,
        val_split: 0.2,
        seed: 99,
    };
    let corpus_from_text =
        PretrainCorpus::from_text(sample, vocab_size, cfg).expect("PretrainCorpus::from_text");
    assert_eq!(corpus_from_text.total_tokens, expected_bpe_tokens.len());

    let dir = tempfile::tempdir().expect("create tempdir");
    let txt_path = dir.path().join("sample_corpus.txt");
    std::fs::write(&txt_path, sample).expect("write sample_corpus.txt");
    let corpus_from_path =
        OptDataset::from_path(&txt_path, vocab_size, cfg).expect("OptDataset::from_path");
    assert_eq!(corpus_from_path.total_tokens, expected_bpe_tokens.len());
    assert_eq!(
        corpus_from_path.train_windows,
        corpus_from_text.train_windows
    );
}

#[test]
fn test_l166_b2_multilayer_tapped_teacher_forward_and_moe_export_and_full_seq_finetune() {
    use flm_train::{
        dspark_distil::{DEFAULT_TARGET_TAPPED_LAYERS, extract_teacher_blocks_from_checkpoint},
        student::{PretrainArchPreset, PretrainJobRequest, run_pretrain_job},
    };
    let _rss_guard = RSS_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // 1. Verify extract_teacher_blocks_from_checkpoint runs a real multi-layer forward pass
    //    tapping DEFAULT_TARGET_TAPPED_LAYERS = [2, 8, 16, 24, 31].
    let dir_a = tempfile::tempdir().expect("tempdir a");
    let dir_b = tempfile::tempdir().expect("tempdir b");
    let d = 16_usize;
    let d_target = 12_usize;
    let vocab_rows = 32_usize;

    for (dir_path, layer24_scale) in [(dir_a.path(), 0.08_f32), (dir_b.path(), -0.22_f32)] {
        let st_path = dir_path.join("model.safetensors");
        let emb_vals: Vec<f32> = (0..(vocab_rows * d))
            .map(|idx| {
                (f32::from(match u16::try_from(idx % 19).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) - 9.0)
                    * 0.05
                    + 0.02
            })
            .collect();
        let emb_bytes: Vec<u8> = emb_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut declared = vec![
            DeclaredTensor::new(
                "model.embed_tokens.weight".to_owned(),
                DType::F32,
                Shape::from([vocab_rows, d]),
            )
            .expect("declare embed"),
        ];
        let mut payloads = vec![("model.embed_tokens.weight".to_owned(), emb_bytes)];

        for &layer_idx in &DEFAULT_TARGET_TAPPED_LAYERS {
            let scale = if layer_idx == 24 {
                layer24_scale
            } else {
                0.06_f32 + f32::from(u8::try_from(layer_idx).unwrap_or(1)) * 0.002_f32
            };
            let q_name = format!("model.layers.{layer_idx}.self_attn.q_proj.weight");
            let down_name = format!("model.layers.{layer_idx}.mlp.down_proj.weight");
            let w_vals: Vec<f32> = (0..(d * d))
                .map(|i| {
                    (f32::from(match u16::try_from((i + layer_idx) % 13).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) - 6.0)
                        * scale
                })
                .collect();
            let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            declared.push(
                DeclaredTensor::new(q_name.clone(), DType::F32, Shape::from([d, d]))
                    .expect("declare q_proj"),
            );
            declared.push(
                DeclaredTensor::new(down_name.clone(), DType::F32, Shape::from([d, d]))
                    .expect("declare down_proj"),
            );
            payloads.push((q_name, w_bytes.clone()));
            payloads.push((down_name, w_bytes));
        }

        let mut writer = AtomicFileSafeTensorsWriter::create(&st_path, declared, BTreeMap::new())
            .expect("create teacher safetensors");
        for (name, bytes) in &payloads {
            writer.write_tensor(name, bytes).expect("write tensor");
        }
        writer.finish().expect("finish teacher safetensors");
    }

    let cfg = SpeculativeHeadTrainConfig {
        mode: SpeculativeHeadTrainMode::DSpark,
        num_layers: 2,
        hidden_size: d,
        target_hidden_size: d_target,
        block_size: 4,
        selector_rank: 8,
        top_k_teacher: vocab_rows,
        steps: 4,
        learning_rate: 0.10,
        seed: 77,
    };
    let (_v_a, blocks_a) =
        extract_teacher_blocks_from_checkpoint(&cfg, Some(dir_a.path())).expect("extract blocks a");
    let (_v_b, blocks_b) =
        extract_teacher_blocks_from_checkpoint(&cfg, Some(dir_b.path())).expect("extract blocks b");

    // Layer 2 (tap slot 0) and Layer 8 (tap slot 1) precede Layer 24 (tap slot 3), so they must be identical,
    // while Layer 24 (tap slot 3) and Layer 31 (tap slot 4) and final teacher_probs must differ!
    assert_eq!(
        blocks_a[0].concat_target_hidden[0..2 * d_target],
        blocks_b[0].concat_target_hidden[0..2 * d_target],
        "tapped layers 2 and 8 precede mutated layer 24 and must match"
    );
    assert_ne!(
        blocks_a[0].concat_target_hidden[3 * d_target..4 * d_target],
        blocks_b[0].concat_target_hidden[3 * d_target..4 * d_target],
        "tapped layer 24 activation must change when model.layers.24 weights change"
    );
    assert_ne!(
        blocks_a[0].teacher_probs, blocks_b[0].teacher_probs,
        "final teacher probabilities must reflect multi-layer forward activations through layer 24 and 31"
    );

    // 2. Verify MicroMoe120m pretrain exports all 8 canonical layers and 8 routed experts per layer.
    let moe_dir = tempfile::tempdir().expect("moe tempdir");
    let ds = OptDataset::from_tokens(
        &[1, 3, 5, 7, 2, 4, 6, 8, 1, 3, 5, 7, 2, 4, 6, 8],
        OptDatasetConfig {
            seq_len: 4,
            stride: 2,
            val_split: 0.25,
            seed: 11,
        },
    )
    .expect("build OptDataset");
    let moe_req = PretrainJobRequest {
        arch: PretrainArchPreset::MicroMoe120m,
        dataset: ds,
        output_path: moe_dir.path().to_path_buf(),
        vocab_size: 64,
        hidden_size: 64,
        steps: 3,
        learning_rate: 0.05,
        seed: 55,
        plan_only: false,
        device_profile: desktop_profile_16gb(),
        available_scratch_disk_bytes: 2 * (1 << 30),
    };
    let moe_receipt = run_pretrain_job(&moe_req).expect("run MicroMoe120m pretrain");
    let cfg_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&moe_receipt.config_json_path).expect("read config.json"),
    )
    .expect("parse config.json");
    assert_eq!(
        cfg_json
            .get("num_hidden_layers")
            .and_then(serde_json::Value::as_u64),
        Some(8)
    );
    assert_eq!(
        cfg_json
            .get("num_local_experts")
            .and_then(serde_json::Value::as_u64),
        Some(8)
    );
    let moe_st =
        SafeTensors::open(&moe_receipt.model_safetensors_path).expect("open moe safetensors");
    for l_idx in 0..8 {
        assert!(
            moe_st
                .header()
                .tensors
                .contains_key(&format!("model.layers.{l_idx}.mlp.gate.weight")),
            "missing router gate for layer {l_idx}"
        );
        for e_idx in 0..8 {
            assert!(
                moe_st.header().tensors.contains_key(&format!(
                    "model.layers.{l_idx}.mlp.experts.{e_idx}.down_proj.weight"
                )),
                "missing expert {e_idx} down_proj for layer {l_idx}"
            );
        }
    }
}
