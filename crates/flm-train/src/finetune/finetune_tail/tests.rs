use flm_common::policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile};

use super::{runner_exec::build_active_runner, *};
use crate::{TinyTrainConfig, trainer::usize_to_f32_bounded};

const ONE_GIB_BYTES: u64 = 1024 * 1024 * 1024;
const TEST_MEM_GUARD_NAME: &str = "l172_d2_gpu_finetune";
const TEST_BASE_CKPT: &str = "base_mt.safetensors";
const TEST_MISSING_CKPT: &str = "in_memory_synthetic_base.safetensors";
const TEST_DATASET_FILE: &str = "train.jsonl";
const TEST_DATASET_LINE: &str = "{\"input_ids\":[2,5,8,11],\"labels\":[5,8,11,14]}\n";
const OUT_FULL: &str = "out_full";
const JOB_FULL: &str = "job_full";
const OUT_RES: &str = "out_res";
const JOB_PAUSED: &str = "job_paused";
const OUT_SYNTH: &str = "out_synth_prov";
const JOB_SYNTH: &str = "job_synth_prov";

fn write_nonzero_multi_target_checkpoint(path: &Path) {
    let (h, kv, inter, v) = (64_usize, 32_usize, 128_usize, 64_usize);
    let val = |i: usize, s: usize| (usize_to_f32_bounded((i + s) % 19) - 9.0) * 0.025;
    let mk_b = |n: usize, s: usize| (0..n).flat_map(|i| val(i, s).to_le_bytes()).collect();
    let mut specs: Vec<(String, [usize; 2], Vec<u8>)> = vec![
        (TENSOR_EMBED_TOKENS.to_owned(), [v, h], mk_b(v * h, 1)),
        (TENSOR_LM_HEAD.to_owned(), [v, h], mk_b(v * h, 2)),
    ];
    for l in 0..2_usize {
        for t in ALL_LORA_PROJECTION_TARGETS {
            let (in_f, out_f) = t.io_dims(h, kv, inter);
            let name = format!(
                "{LAYER_PREFIX}{l}.{}.{}{SFX_WEIGHT}",
                t.submodule_str(),
                t.as_str()
            );
            specs.push((
                name,
                [out_f, in_f],
                mk_b(out_f * in_f, l * 11 + t.slot_index() + 3),
            ));
        }
    }
    let decl = specs
        .iter()
        .map(|(n, s, _)| DeclaredTensor::new(n.clone(), DType::F32, Shape::from(*s)).expect("d"))
        .collect();
    let mut writer =
        AtomicFileSafeTensorsWriter::create(path, decl, BTreeMap::new()).expect("writer");
    for (n, _, b) in &specs {
        writer.write_tensor(n, b).expect("write");
    }
    writer.finish().expect("finish");
}

fn make_req(
    d: &Path,
    (base, ds): (&Path, &Path),
    (od, jd): (&str, &str),
    stop_after_step: Option<usize>,
    resume_from: Option<PathBuf>,
    vram_bytes: u64,
) -> FinetuneJobRequest {
    let f = |t: LoraProjectionTarget| t.as_str().to_owned();
    let memory = MemoryProfile {
        total_ram_bytes: 4 * ONE_GIB_BYTES,
        available_budget_bytes: 2 * ONE_GIB_BYTES,
        device_local_budget_bytes: vram_bytes,
        pressure: MemoryPressure::Normal,
        architecture: MemoryArchitecture::Unified,
        reclaimable_breakdown: None,
    };
    FinetuneJobRequest {
        base_checkpoint_path: base.to_path_buf(),
        dataset_jsonl_path: Some(ds.to_path_buf()),
        output_adapter_dir: d.join(od),
        job_dir: d.join(jd),
        rank: 4,
        alpha: 8.0,
        target_modules: ALL_LORA_PROJECTION_TARGETS.map(f).to_vec(),
        max_seq_len: 16,
        micro_batch_size: 1,
        steps: 6,
        learning_rate: 0.008,
        seed: 172,
        plan_only: false,
        is_background_service: false,
        resume_from,
        stop_after_step,
        resource_limits: None,
        device_profile: DeviceProfile {
            memory,
            ..DeviceProfile::default()
        },
        available_scratch_disk_bytes: ONE_GIB_BYTES,
    }
}

fn assert_peft_sha256_provenance(
    adapter_dir: &Path,
    expected_path: &Path,
    expected_sha: Option<&str>,
) -> String {
    let bundle = LoadedAdapterBundle::load(adapter_dir).expect("load PEFT bundle");
    let cfg = bundle.config.expect("adapter_config.json");
    assert_eq!(
        cfg.base_model_name_or_path.as_deref(),
        Some(expected_path.to_string_lossy().as_ref())
    );
    let digest = cfg.base_digest_sha256.expect("base_digest_sha256");
    assert_eq!(digest.len(), SHA256_HEX_LEN);
    assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    if let Some(exp) = expected_sha {
        assert_eq!(digest, exp);
    }
    let st = SafeTensors::open(adapter_dir.join(PEFT_ADAPTER_WEIGHTS_FILENAME)).expect("open st");
    assert_eq!(
        st.header()
            .metadata
            .get(flm_safetensors::META_SOURCE_DIGESTS)
            .map(String::as_str),
        Some(digest.as_str())
    );
    digest
}

fn write_zero_tiny_checkpoint(path: &Path) {
    let (h, v) = (64_usize, 64_usize);
    let zeros = vec![0_u8; v * h * size_of::<f32>()];
    let decl = vec![
        DeclaredTensor::new(
            TENSOR_EMBED_TOKENS.to_owned(),
            DType::F32,
            Shape::from([v, h]),
        )
        .expect("decl embed"),
        DeclaredTensor::new(
            format!("{LAYER_PREFIX}0.self_attn.q_proj{SFX_WEIGHT}"),
            DType::F32,
            Shape::from([h, h]),
        )
        .expect("decl q_proj"),
    ];
    let q_zeros = vec![0_u8; h * h * size_of::<f32>()];
    let mut writer =
        AtomicFileSafeTensorsWriter::create(path, decl, BTreeMap::new()).expect("writer");
    writer
        .write_tensor(TENSOR_EMBED_TOKENS, &zeros)
        .expect("write embed");
    writer
        .write_tensor(
            &format!("{LAYER_PREFIX}0.self_attn.q_proj{SFX_WEIGHT}"),
            &q_zeros,
        )
        .expect("write q_proj");
    writer.finish().expect("finish");
}

#[test]
fn test_peft_export_records_real_sha256_provenance_for_in_memory_and_tiny_runners() {
    let serial_guard = flm_testkit::gpu::serial_guard();
    let dir = tempfile::tempdir().expect("tempdir");
    let d = dir.path();
    let (tiny_base, missing_base, ds) = (
        d.join("tiny_zero_base.safetensors"),
        d.join(TEST_MISSING_CKPT),
        d.join(TEST_DATASET_FILE),
    );
    write_zero_tiny_checkpoint(&tiny_base);
    let expected_tiny_sha = hex::encode(Sha256::digest(
        std::fs::read(&tiny_base).expect("read tiny_base"),
    ));
    std::fs::write(&ds, TEST_DATASET_LINE).expect("ds");

    let mut tiny_req = make_req(d, (&tiny_base, &ds), (OUT_SYNTH, JOB_SYNTH), None, None, 0);
    tiny_req.steps = 2;
    tiny_req.target_modules = vec![LoraProjectionTarget::QProj.as_str().to_owned()];
    let receipt = run_finetune_job_controlled(&tiny_req, None, None, None).expect("tiny");
    assert_eq!(receipt.status, FinetuneJobStatus::Completed);
    assert_peft_sha256_provenance(
        &tiny_req.output_adapter_dir,
        &tiny_base,
        Some(&expected_tiny_sha),
    );

    let topo = BaseCheckpointTopology {
        num_layers: 1,
        hidden_size: 64,
        intermediate_size: 64,
        vocab_size: 64,
        kv_dim: Some(64),
        cfg_q_heads: Some(2),
        cfg_kv_heads: Some(2),
        has_nonzero_weights: false,
        tie_word_embeddings: false,
        raw_cfg: Arc::new(checkpoint_io::RawBaseModelConfig::default()),
    };
    let mut in_mem_req_a = make_req(
        d,
        (&missing_base, &ds),
        ("out_in_mem_a", "job_in_mem_a"),
        None,
        None,
        0,
    );
    in_mem_req_a.target_modules = vec![LoraProjectionTarget::QProj.as_str().to_owned()];
    let (runner_a, _) = build_active_runner(
        &in_mem_req_a,
        &topo,
        None,
        vec![LoraProjectionTarget::QProj],
        None,
    )
    .expect("runner_a");
    runner_a
        .export_final(&in_mem_req_a, 4)
        .expect("export in-memory seed 172");
    let sha_a =
        assert_peft_sha256_provenance(&in_mem_req_a.output_adapter_dir, &missing_base, None);

    let mut in_mem_req_b = in_mem_req_a;
    in_mem_req_b.seed = 999;
    in_mem_req_b.output_adapter_dir = d.join("out_in_mem_b");
    let (runner_b, _) = build_active_runner(
        &in_mem_req_b,
        &topo,
        None,
        vec![LoraProjectionTarget::QProj],
        None,
    )
    .expect("runner_b");
    runner_b
        .export_final(&in_mem_req_b, 4)
        .expect("export in-memory seed 999");
    let sha_b =
        assert_peft_sha256_provenance(&in_mem_req_b.output_adapter_dir, &missing_base, None);
    assert_ne!(
        sha_a, sha_b,
        "different in-memory frozen base weights must yield distinct SHA-256"
    );
    drop(serial_guard);
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn create_test_vulkan_device() -> Option<Arc<dyn gpu_compute::ComputeDevice>> {
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan ComputeDevice unavailable in finetune_tail test");
            None
        }
    }
}

#[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
fn create_test_vulkan_device() -> Option<Arc<dyn gpu_compute::ComputeDevice>> {
    None
}

#[test]
fn test_run_finetune_job_controlled_gpu_all_seven_targets_monotonic_loss_and_resume_within_rss() {
    let serial_guard = flm_testkit::gpu::serial_guard();
    let explicit_dev = create_test_vulkan_device();
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    let Some(ref dev) = explicit_dev else {
        assert!(!flm_testkit::require_gpu_env());
        flm_testkit::warn_no_gpu();
        drop(serial_guard);
        return;
    };
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    let ed = Some(dev);
    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    let ed = explicit_dev.as_ref();
    let mem_guard = flm_testkit::MemoryGuard::new(ONE_GIB_BYTES, TEST_MEM_GUARD_NAME);
    let dir = tempfile::tempdir().expect("tempdir");
    let d = dir.path();
    let (base, ds) = (d.join(TEST_BASE_CKPT), d.join(TEST_DATASET_FILE));
    write_nonzero_multi_target_checkpoint(&base);
    let expected_sha = hex::encode(Sha256::digest(std::fs::read(&base).expect("read base")));
    std::fs::write(&ds, TEST_DATASET_LINE).expect("ds");
    let bd = (base.as_path(), ds.as_path());
    let vram = 2 * ONE_GIB_BYTES;
    let req = make_req(d, bd, (OUT_FULL, JOB_FULL), None, None, vram);
    let receipt = run_finetune_job_controlled_with_device(&req, None, None, None, ed).expect("gpu");
    assert_eq!(receipt.status, FinetuneJobStatus::Completed);
    assert_eq!(receipt.loss_history.len(), 6);
    assert!(receipt.loss_history.windows(2).all(|w| w[1] < w[0]));
    assert_peft_sha256_provenance(&req.output_adapter_dir, &base, Some(&expected_sha));
    let bundle = LoadedAdapterBundle::load(&req.output_adapter_dir).expect("load PEFT bundle");
    assert_eq!(bundle.deltas.len(), 14);
    for l in 0..2_usize {
        for t in ALL_LORA_PROJECTION_TARGETS {
            let key = format!("{LAYER_PREFIX}{l}.{}.{}", t.submodule_str(), t.as_str());
            let dl = bundle.deltas.get(&key).expect("delta");
            let (in_f, out_f) = t.io_dims(64, 32, 128);
            assert_eq!((dl.in_features, dl.out_features, dl.rank), (in_f, out_f, 4));
        }
    }
    let p_req = make_req(d, bd, (OUT_RES, JOB_PAUSED), Some(3), None, vram);
    let paused =
        run_finetune_job_controlled_with_device(&p_req, None, None, None, ed).expect("pause");
    assert_eq!(paused.status, FinetuneJobStatus::Paused);
    assert_eq!(paused.completed_steps, 3);
    let r_ckpt = Some(paused.step_checkpoint_path);
    let r_req = make_req(d, bd, (OUT_RES, JOB_PAUSED), None, r_ckpt, vram);
    let resumed =
        run_finetune_job_controlled_with_device(&r_req, None, None, None, ed).expect("resume");
    assert_eq!(resumed.status, FinetuneJobStatus::Completed);
    for (a, b) in receipt.loss_history.iter().zip(&resumed.loss_history) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(flm_model::current_peak_rss_bytes() < ONE_GIB_BYTES);
    mem_guard.assert_within_budget();
    drop(explicit_dev);
    drop(serial_guard);
}

#[test]
fn test_tiny_masked_unmasked_finite_diff_parity_and_packed_u32_shape_validation() {
    let mut tiny = TinyCpuTrainer::new_seeded(TinyTrainConfig::new(2, 16, 32, 32, 4, 2.0), 91);
    let mut tape = Tape::new(
        crate::saved::SavedTensors::from_policy(flm_model::ArenaPolicy::TrainingRetained {
            num_layers: 2,
            seq_len: 4,
            micro_batch_size: 1,
            hidden_size: 16,
            retained_bytes_cap: 1024 * 1024,
        })
        .expect("saved tensors"),
        flm_common::LayerIdx::new(0),
    );
    let tokens = [2_u32, 5, 9, 13];
    let labels = [5_i32, 9, 13, 17];
    let mask_plan = crate::forward::SequenceMaskPlan::single_sequence(4).expect("single_sequence");
    let ce_cfg = crate::forward::ChunkedCrossEntropyConfig::default();

    let (bwd_loss, grads, _) = tiny
        .forward_and_backward_masked(&mut tape, &tokens, &labels, &mask_plan)
        .expect("forward_and_backward_masked all >= 0");
    let (_, ce_rep) = tiny
        .forward_and_chunked_loss_with_tape(&mut tape, &tokens, &labels, &mask_plan, ce_cfg)
        .expect("forward_and_chunked_loss_with_tape");
    assert!(
        (bwd_loss - ce_rep.loss).abs() <= 1.0e-6,
        "forward_and_backward_masked loss {bwd_loss} must match forward_and_chunked_loss_with_tape {}",
        ce_rep.loss
    );

    let eps = 1.0e-3_f32;
    for (ad_idx, ana_grad) in grads.iter().enumerate() {
        for p_idx in [0_usize, 2, 5] {
            let orig = tiny.adapters[ad_idx].lora_a[p_idx];
            tiny.adapters[ad_idx].lora_a[p_idx] = orig + eps;
            let (_, plus_rep) = tiny
                .forward_and_chunked_loss_with_tape(&mut tape, &tokens, &labels, &mask_plan, ce_cfg)
                .expect("plus_rep");
            tiny.adapters[ad_idx].lora_a[p_idx] = orig - eps;
            let (_, minus_rep) = tiny
                .forward_and_chunked_loss_with_tape(&mut tape, &tokens, &labels, &mask_plan, ce_cfg)
                .expect("minus_rep");
            tiny.adapters[ad_idx].lora_a[p_idx] = orig;
            let num = (plus_rep.loss - minus_rep.loss) / (2.0 * eps);
            assert!(
                (ana_grad.d_lora_a[p_idx] - num).abs() <= 2.5e-3,
                "adapter {ad_idx} lora_a[{p_idx}] analytical {} != chunked finite-diff {num}",
                ana_grad.d_lora_a[p_idx]
            );
        }
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let st_path = dir.path().join("bad_u32_50x6.safetensors");
    let decl = vec![
        DeclaredTensor::new("w".to_owned(), DType::U32, Shape::from([50, 6])).expect("decl u32"),
    ];
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&st_path, decl, BTreeMap::new()).expect("writer");
    writer
        .write_tensor("w", &vec![0_u8; 50 * 6 * size_of::<u32>()])
        .expect("write u32");
    writer.finish().expect("finish");
    let st = SafeTensors::open(&st_path).expect("open st");
    let mut dst = vec![0.0_f32; 50 * 50];
    let res = checkpoint_io::read_validated_f32(&st, "w", &[50, 50], &mut dst);
    assert!(
        matches!(res, Err(JobError::Checkpoint(_))),
        "read_validated_f32 must reject [50, 6] DType::U32 for exp=[50, 50], got {res:?}"
    );
}
