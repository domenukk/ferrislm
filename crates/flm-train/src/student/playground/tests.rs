use super::*;
use crate::{
    distil::TrainableLinear,
    finetune::JobError,
    optim::JobSeededRng,
    student::{
        StudentInitScheme, StudentScratchRequest, StudentTrainableState,
        export_student_checkpoint_and_safetensors,
    },
};

mod student_playground_tests {
    use flm_common::policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, StorageProfile, ThermalProfile,
    };
    use flm_safetensors::SafeTensors;

    use super::*;

    #[test]
    fn test_student_playground_distinct_projections_and_causal_context() {
        let (h, vocab) = (64_usize, 64_usize);
        let embed: Vec<f32> = (0..vocab * h)
            .map(|idx| {
                (f32::from(match u16::try_from(idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) * 0.03125)
                    .sin()
            })
            .collect();
        let tokens = [1_u32, 5, 9, 13];
        assert_ne!(
            causal_prefix_context(&embed, &tokens, 0, vocab, h),
            causal_prefix_context(&embed, &tokens, 3, vocab, h)
        );
        let mut d_embed_hidden = vec![0.0_f32; tokens.len() * h];
        accumulate_causal_prefix_grad(&mut d_embed_hidden, &vec![1.0_f32; h], 3, h);
        assert!(
            d_embed_hidden[0..h].iter().all(|&g| g > 0.0)
                && d_embed_hidden[3 * h..4 * h]
                    .iter()
                    .all(|&g| g > d_embed_hidden[0])
        );

        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let teacher_path = dir.path().join("teacher.safetensors");
        let mut rng = JobSeededRng::new(7);
        let t_emb = StudentInitScheme::XavierNormal.sample_matrix(vocab, h, 1, false, &mut rng);
        let t_head = StudentInitScheme::XavierNormal.sample_matrix(vocab, h, 1, false, &mut rng);

        let t_state = StudentTrainableState {
            embed_tokens: t_emb,
            attn_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            gate_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            up_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            down_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            lm_head: TrainableLinear {
                in_features: h,
                out_features: vocab,
                master_weights: t_head,
                grad_weights: vec![0.0; vocab * h],
            },
        };
        let profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: 16 << 30,
                available_budget_bytes: 16 << 30,
                device_local_budget_bytes: 16 << 30,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            storage: StorageProfile::default(),
            compute: ComputeProfile::default(),
            limits: DeviceLimits::default(),
            thermal: ThermalProfile::default(),
        };
        let scratch_req = StudentScratchRequest {
            output_dir: dir.path().to_path_buf(),
            init_scheme: StudentInitScheme::ScaledResidual,
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: h,
            tie_word_embeddings: false,
            corpus_tokens: tokens.to_vec(),
            steps: 1,
            learning_rate: 0.05,
            seed: 7,
            resume_from: None,
            is_background_service: false,
            device_profile: profile.clone(),
            available_scratch_disk_bytes: 1 << 30,
        };
        let (_, exported_teacher, _) =
            export_student_checkpoint_and_safetensors(&scratch_req, &t_state)
                .unwrap_or_else(|e| panic!("export teacher: {e}"));
        std::fs::copy(&exported_teacher, &teacher_path)
            .unwrap_or_else(|e| panic!("copy teacher: {e}"));

        let receipt = run_two_phase_teacher_student_distil(&DistilPlaygroundRequest {
            teacher_checkpoint_path: teacher_path,
            student_checkpoint_path: None,
            output_path: dir.path().join("student_out"),
            corpus_tokens: vec![1, 5, 9, 13, 2, 6, 10, 14],
            top_k: 64,
            kl_alpha: 0.7,
            coverage_floor: 0.1,
            student_hidden_size: h,
            steps: 6,
            learning_rate: 0.06,
            seed: 42,
            plan_only: false,
            device_profile: profile,
            available_scratch_disk_bytes: 1 << 30,
        })
        .unwrap_or_else(|e| panic!("distil failed: {e}"));
        assert!(
            receipt.final_kl < receipt.initial_kl
                && receipt.final_total_loss < receipt.initial_total_loss
        );
        let st = SafeTensors::open(&receipt.student_safetensors_path)
            .unwrap_or_else(|e| panic!("open st: {e}"));
        let q_bytes = st
            .tensor_bytes("model.layers.0.self_attn.q_proj.weight")
            .unwrap_or_else(|e| panic!("q: {e}"));
        let g_bytes = st
            .tensor_bytes("model.layers.0.mlp.gate_proj.weight")
            .unwrap_or_else(|e| panic!("g: {e}"));
        let u_bytes = st
            .tensor_bytes("model.layers.0.mlp.up_proj.weight")
            .unwrap_or_else(|e| panic!("u: {e}"));
        let d_bytes = st
            .tensor_bytes("model.layers.0.mlp.down_proj.weight")
            .unwrap_or_else(|e| panic!("d: {e}"));
        assert_ne!(q_bytes, g_bytes);
        assert_ne!(g_bytes, u_bytes);
        assert_ne!(u_bytes, d_bytes);
        assert_ne!(q_bytes, d_bytes);
    }

    #[test]
    fn test_l167_d1_train_authenticity_closure_gate_r() {
        use std::collections::BTreeMap;

        use flm_common::{DType, Shape};
        use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};

        use crate::dspark_distil::{
            SpeculativeHeadTrainConfig, SpeculativeHeadTrainMode,
            extract_teacher_blocks_from_checkpoint,
        };

        let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));
        let profile = DeviceProfile {
            memory: MemoryProfile {
                total_ram_bytes: 16 << 30,
                available_budget_bytes: 16 << 30,
                device_local_budget_bytes: 16 << 30,
                pressure: MemoryPressure::Normal,
                architecture: MemoryArchitecture::Unified,
                reclaimable_breakdown: None,
            },
            storage: StorageProfile::default(),
            compute: ComputeProfile::default(),
            limits: DeviceLimits::default(),
            thermal: ThermalProfile::default(),
        };

        // 1. Gate R (student_playground): nonexistent student_checkpoint_path must fail loudly,
        //    and valid student_checkpoint_path must load initial student weights.
        let (h, vocab) = (64_usize, 64_usize);
        let mut rng = JobSeededRng::new(19);
        let t_state = StudentTrainableState {
            embed_tokens: StudentInitScheme::XavierNormal
                .sample_matrix(vocab, h, 1, false, &mut rng),
            attn_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            gate_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            up_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            down_proj: TrainableLinear::new_seeded(h, h, &mut rng),
            lm_head: TrainableLinear::new_seeded(h, vocab, &mut rng),
        };
        let scratch_req = StudentScratchRequest {
            output_dir: dir.path().to_path_buf(),
            init_scheme: StudentInitScheme::ScaledResidual,
            vocab_size: vocab,
            hidden_size: h,
            intermediate_size: h,
            tie_word_embeddings: false,
            corpus_tokens: vec![1, 2, 3, 4],
            steps: 1,
            learning_rate: 0.05,
            seed: 19,
            resume_from: None,
            is_background_service: false,
            device_profile: profile.clone(),
            available_scratch_disk_bytes: 1 << 30,
        };
        let (_, teacher_path, _) =
            export_student_checkpoint_and_safetensors(&scratch_req, &t_state)
                .unwrap_or_else(|e| panic!("export teacher: {e}"));

        let base_distil_req = DistilPlaygroundRequest {
            teacher_checkpoint_path: teacher_path.clone(),
            student_checkpoint_path: Some(dir.path().join("nonexistent_student.safetensors")),
            output_path: dir.path().join("distil_missing_student"),
            corpus_tokens: vec![1, 2, 3, 4, 5, 6],
            top_k: 64,
            kl_alpha: 0.7,
            coverage_floor: 0.1,
            student_hidden_size: h,
            steps: 2,
            learning_rate: 0.05,
            seed: 42,
            plan_only: false,
            device_profile: profile.clone(),
            available_scratch_disk_bytes: 1 << 30,
        };
        assert!(run_two_phase_teacher_student_distil(&base_distil_req).is_err());
        let ok_from_ckpt = run_two_phase_teacher_student_distil(&DistilPlaygroundRequest {
            student_checkpoint_path: Some(teacher_path.clone()),
            output_path: dir.path().join("distil_loaded_student"),
            ..base_distil_req
        })
        .unwrap_or_else(|e| panic!("distil with valid student_checkpoint_path: {e}"));
        assert!(ok_from_ckpt.final_kl <= ok_from_ckpt.initial_kl);

        // 2. Gate R (dspark_distil_tail): 6-layer checkpoint (ckpt_layer_count = 6 < 32) must evaluate
        //    only 0..6 without wrapping modulo 6 up to 32.
        let (d_s, d_t, v_s) = (16_usize, 12_usize, 32_usize);
        let (ckpt_alpha, ckpt_beta) = (dir.path().join("ckpt_alpha"), dir.path().join("ckpt_beta"));
        for (sub_dir, layer5_scale) in [(&ckpt_alpha, 0.05_f32), (&ckpt_beta, -0.25_f32)] {
            std::fs::create_dir_all(sub_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
            let emb_bytes: Vec<u8> = (0..(v_s * d_s))
                .flat_map(|i| {
                    (((f32::from(match u16::try_from(i % 17).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    }) - 8.0)
                        * 0.04)
                        + 0.01)
                        .to_le_bytes()
                })
                .collect();
            let mut declared = vec![
                DeclaredTensor::new(
                    "model.embed_tokens.weight".to_owned(),
                    DType::F32,
                    Shape::from([v_s, d_s]),
                )
                .unwrap_or_else(|e| panic!("declare: {e}")),
            ];
            let mut payloads = vec![("model.embed_tokens.weight".to_owned(), emb_bytes)];
            for l_idx in 0..6_usize {
                let sc = if l_idx == 5 { layer5_scale } else { 0.04_f32 };
                let q_name = format!("model.layers.{l_idx}.self_attn.q_proj.weight");
                let w_bytes: Vec<u8> = (0..(d_s * d_s))
                    .flat_map(|i| {
                        ((f32::from(match u16::try_from((i + l_idx) % 11).as_ref() {
                            Ok(&val) => val,
                            Err(_overflow) => 0,
                        }) - 5.0)
                            * sc)
                            .to_le_bytes()
                    })
                    .collect();
                declared.push(
                    DeclaredTensor::new(q_name.clone(), DType::F32, Shape::from([d_s, d_s]))
                        .unwrap_or_else(|e| panic!("declare q: {e}")),
                );
                payloads.push((q_name, w_bytes));
            }
            let mut writer = AtomicFileSafeTensorsWriter::create(
                sub_dir.join("model.safetensors"),
                declared,
                BTreeMap::new(),
            )
            .unwrap_or_else(|e| panic!("writer: {e}"));
            for (name, bytes) in &payloads {
                writer
                    .write_tensor(name, bytes)
                    .unwrap_or_else(|e| panic!("write: {e}"));
            }
            writer.finish().unwrap_or_else(|e| panic!("finish: {e}"));
        }
        let dspark_cfg = SpeculativeHeadTrainConfig {
            mode: SpeculativeHeadTrainMode::DSpark,
            num_layers: 2,
            hidden_size: d_s,
            target_hidden_size: d_t,
            block_size: 4,
            selector_rank: 8,
            top_k_teacher: v_s,
            steps: 2,
            learning_rate: 0.1,
            seed: 42,
        };
        let (_, blocks_alpha) =
            extract_teacher_blocks_from_checkpoint(&dspark_cfg, Some(&ckpt_alpha))
                .unwrap_or_else(|e| panic!("extract alpha: {e}"));
        let (_, blocks_beta) =
            extract_teacher_blocks_from_checkpoint(&dspark_cfg, Some(&ckpt_beta))
                .unwrap_or_else(|e| panic!("extract beta: {e}"));
        assert_eq!(
            blocks_alpha[0].concat_target_hidden[0..4 * d_t],
            blocks_beta[0].concat_target_hidden[0..4 * d_t]
        );
        assert_ne!(
            blocks_alpha[0].concat_target_hidden[4 * d_t..5 * d_t],
            blocks_beta[0].concat_target_hidden[4 * d_t..5 * d_t]
        );
        verify_l167_d1_pretrain_finetune_and_redb_gate_r(dir.path(), &teacher_path, profile);
    }

    fn verify_l167_d1_pretrain_finetune_and_redb_gate_r(
        dir_path: &std::path::Path,
        teacher_path: &std::path::Path,
        profile: DeviceProfile,
    ) {
        use std::collections::BTreeMap;

        use flm_common::{DType, Shape};
        use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};

        use crate::{
            finetune::{FinetuneJobRequest, run_finetune_job_controlled},
            trajectory_curator::{
                REDB_FILE_MAGIC, TrajectoryDatasetCurator, TrajectoryRatingFilter,
            },
        };

        // 3. Gate R (pretrain.rs): exported checkpoint must include k_proj, v_proj, o_proj per layer.
        let ds = OptDataset::from_tokens(
            &[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            OptDatasetConfig {
                seq_len: 4,
                stride: 2,
                val_split: 0.25,
                seed: 7,
            },
        )
        .unwrap_or_else(|e| panic!("dataset: {e}"));
        let pretrain_rec = run_pretrain_job(&PretrainJobRequest {
            arch: PretrainArchPreset::Nano15m,
            dataset: ds,
            output_path: dir_path.join("pretrain_nano"),
            vocab_size: 64,
            hidden_size: 64,
            steps: 2,
            learning_rate: 0.05,
            seed: 99,
            plan_only: false,
            device_profile: profile.clone(),
            available_scratch_disk_bytes: 1 << 30,
        })
        .unwrap_or_else(|e| panic!("pretrain: {e}"));
        let pt_st = SafeTensors::open(&pretrain_rec.model_safetensors_path)
            .unwrap_or_else(|e| panic!("st: {e}"));
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            assert!(
                pt_st
                    .header()
                    .tensors
                    .contains_key(&format!("model.layers.0.self_attn.{proj}.weight"))
            );
        }

        // 4. Gate R (finetune_tail.rs): truncated safetensors or mismatched tensor shape must fail with JobError::Checkpoint.
        let valid_bytes =
            std::fs::read(teacher_path).unwrap_or_else(|e| panic!("read teacher: {e}"));
        let truncated_st = dir_path.join("truncated_base.safetensors");
        std::fs::write(&truncated_st, &valid_bytes[..valid_bytes.len() - 64])
            .unwrap_or_else(|e| panic!("write: {e}"));
        let ds_jsonl = dir_path.join("ft.jsonl");
        std::fs::write(
            &ds_jsonl,
            "{\"input_ids\":[1,2,3,4],\"labels\":[2,3,4,5]}\n",
        )
        .unwrap_or_else(|e| panic!("jsonl: {e}"));
        let ft_req = FinetuneJobRequest {
            base_checkpoint_path: truncated_st,
            dataset_jsonl_path: Some(ds_jsonl),
            output_adapter_dir: dir_path.join("ft_adapter"),
            job_dir: dir_path.join("ft_job"),
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".to_owned()],
            max_seq_len: 8,
            micro_batch_size: 1,
            steps: 1,
            learning_rate: 0.05,
            seed: 42,
            plan_only: false,
            is_background_service: false,
            resume_from: None,
            stop_after_step: None,
            resource_limits: None,
            device_profile: profile,
            available_scratch_disk_bytes: 1 << 30,
        };
        assert!(matches!(
            run_finetune_job_controlled(&ft_req, None, None, None),
            Err(JobError::Checkpoint(_))
        ));
        let bad_shape_st = dir_path.join("bad_shape_base.safetensors");
        let mut bad_writer = AtomicFileSafeTensorsWriter::create(
            &bad_shape_st,
            vec![
                DeclaredTensor::new(
                    "model.embed_tokens.weight".to_owned(),
                    DType::F32,
                    Shape::from([64, 64]),
                )
                .unwrap_or_else(|e| panic!("declare emb: {e}")),
                DeclaredTensor::new(
                    "model.layers.0.self_attn.q_proj.weight".to_owned(),
                    DType::F32,
                    Shape::from([16, 16]),
                )
                .unwrap_or_else(|e| panic!("declare bad q: {e}")),
            ],
            BTreeMap::new(),
        )
        .unwrap_or_else(|e| panic!("bad writer: {e}"));
        bad_writer
            .write_tensor("model.embed_tokens.weight", &vec![0_u8; 64 * 64 * 4])
            .unwrap_or_else(|e| panic!("write emb: {e}"));
        bad_writer
            .write_tensor(
                "model.layers.0.self_attn.q_proj.weight",
                &vec![0_u8; 16 * 16 * 4],
            )
            .unwrap_or_else(|e| panic!("write bad q: {e}"));
        bad_writer
            .finish()
            .unwrap_or_else(|e| panic!("finish bad: {e}"));
        let bad_shape_req = FinetuneJobRequest {
            base_checkpoint_path: bad_shape_st,
            ..ft_req
        };
        assert!(matches!(
            run_finetune_job_controlled(&bad_shape_req, None, None, None),
            Err(JobError::Checkpoint(_))
        ));

        // 5. Gate R (redb_reader.rs): full BPE token IDs (> 32 tokens, no `% 28 + 2`) and metadata-derived flags.
        let mut redb_img = Vec::from(REDB_FILE_MAGIC);
        redb_img.resize(4096, 0_u8);
        let long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
        let snap_json = serde_json::json!({
            "conversation_id": "conv_gate_r",
            "nodes": {
                "n1": { "created_at": 1, "execution_status": "completed", "message": { "role": "user", "content": [{"Text": "hello world"}] } },
                "n2": { "created_at": 2, "execution_status": "completed", "message": { "role": "assistant", "content": [{"Text": long_text}] } }
            }
        });
        redb_img.extend_from_slice(
            &serde_json::to_vec(&snap_json).unwrap_or_else(|e| panic!("json: {e}")),
        );
        redb_img.resize(8192, 0_u8);
        let curated = TrajectoryDatasetCurator::from_redb_bytes(
            &redb_img,
            TrajectoryRatingFilter::AllHighSignal,
        )
        .unwrap_or_else(|e| panic!("from_redb_bytes: {e}"));
        let assistant_turn = &curated.trajectories()[0].turns[1];
        assert!(
            assistant_turn.token_ids.len() > 32
                && assistant_turn.token_ids.iter().any(|&id| id >= 30)
        );
        assert!(!assistant_turn.diff_accepted && !assistant_turn.user_starred);
    }
}
