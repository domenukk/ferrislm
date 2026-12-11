// verification-level: V5
//! Gate R parity & fail-loud guard tests for native layer-scoped `StrataPack` shard slicing
//! (`strata_shard.json`, `slice_local_strata_pack`, `slice_remote_strata_pack_from_sources`,
//! and automatic `ResidentFast` local RAM pinning on mobile budgets).

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use flm_common::{
    Error, Result,
    memory_budget::{
        GIB_BYTES, MIB_BYTES, ResolvedStrataResidency, StrataDuChoice, StrataResidencyMode,
    },
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    FILE_STRATA_SHARD_MANIFEST, StrataExpertFormat, StrataGpuPolicy, StrataModel,
    StrataModelOpenOptions, StrataRemoteSliceSources, StrataShardManifest, StrataShardSliceOptions,
    SyntheticStrataOptions, build_synthetic_strata_pack_files, slice_local_strata_pack,
    slice_remote_strata_pack_from_sources, write_synthetic_strata_pack,
};
use flm_safetensors::{ByteSource, SliceSource};

const SEED_Q3K: u64 = 0x2040_C0DE_0001;
const SEED_NVFP4: u64 = 0x2040_C0DE_0002;
const MAX_ALLOWED_LOGIT_DIFF: f32 = 1.0e-5;
const PIXEL_FOLD_TOTAL_MIB: u64 = 11_980;
const PIXEL_FOLD_AVAIL_MIB: u64 = 7_400;
const TEST_CTX_LEN: usize = 256;

fn pixel_fold_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: PIXEL_FOLD_TOTAL_MIB * MIB_BYTES,
            available_budget_bytes: PIXEL_FOLD_AVAIL_MIB * MIB_BYTES,
            device_local_budget_bytes: PIXEL_FOLD_AVAIL_MIB * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

fn open_opts_with_budget(
    residency_mode: StrataResidencyMode,
    du_choice: StrataDuChoice,
    explicit_memory_budget_bytes: Option<u64>,
) -> StrataModelOpenOptions {
    StrataModelOpenOptions {
        device_profile: pixel_fold_profile(),
        residency_mode,
        du_choice,
        requested_context_len: TEST_CTX_LEN,
        explicit_memory_budget_bytes,
        gpu_device: None,
        gpu_policy: StrataGpuPolicy::Disabled,
    }
}

fn argmax_token(logits: &[f32]) -> Result<u32> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx)
        .map_err(|err| Error::InvalidShape(format!("vocab index overflows u32: {err}")))
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "logit lengths must match");
    let mut max_diff = 0.0f32;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite logit detected: {a} vs {b}"
        );
        max_diff = max_diff.max((a - b).abs());
    }
    max_diff
}

fn take_file(files: &mut BTreeMap<String, Vec<u8>>, name: &str) -> Result<Vec<u8>> {
    files
        .remove(name)
        .ok_or_else(|| Error::Config(format!("synthetic fixture missing '{name}'")))
}

fn build_remote_slice_sources(opts: SyntheticStrataOptions) -> Result<StrataRemoteSliceSources> {
    let mut files = build_synthetic_strata_pack_files(opts)?;
    let skel: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_file(
        &mut files,
        "model-skeleton.gguf",
    )?));
    let exp: Arc<dyn ByteSource> =
        Arc::new(SliceSource::new(take_file(&mut files, "experts.bin")?));
    let du_q4: Arc<dyn ByteSource> = Arc::new(SliceSource::new(take_file(
        &mut files,
        "latent_dense_q4.bin",
    )?));
    let ple: Arc<dyn ByteSource> =
        Arc::new(SliceSource::new(take_file(&mut files, "ple-fp8.gguf")?));
    let model_json = files.remove("model.json");
    let native_experts_txt = take_file(&mut files, "native_experts.txt")?;
    let labels_bin = take_file(&mut files, "labels.bin")?;

    let mut scales_f32 = BTreeMap::new();
    let mut tokenizer_files = BTreeMap::new();
    for (k, v) in files {
        if let Some(rest) = k
            .strip_prefix("scales/l")
            .and_then(|s| s.strip_suffix(".f32"))
        {
            let layer_idx = rest
                .parse::<usize>()
                .map_err(|err| Error::Config(format!("invalid scale layer '{rest}': {err}")))?;
            scales_f32.insert(layer_idx, v);
        } else if k.starts_with("tokenizer/") {
            tokenizer_files.insert(k, v);
        }
    }

    Ok(StrataRemoteSliceSources {
        skeleton_gguf: skel,
        experts_bin: exp,
        latent_dense: du_q4,
        latent_dense_is_q4: true,
        ple_gguf: Some(ple),
        model_json,
        native_experts_txt,
        labels_bin,
        scales_f32,
        tokenizer_files,
    })
}

fn assert_files_byte_identical(lhs_dir: &Path, rhs_dir: &Path, filenames: &[&str]) -> Result<()> {
    for &name in filenames {
        let lhs = fs::read(lhs_dir.join(name)).map_err(Error::Io)?;
        let rhs = fs::read(rhs_dir.join(name)).map_err(Error::Io)?;
        assert_eq!(
            lhs,
            rhs,
            "local vs remote sliced file '{name}' differed ({} B vs {} B)",
            lhs.len(),
            rhs.len()
        );
    }
    Ok(())
}

fn assert_three_shard_step_and_batch_parity(
    full: &StrataModel,
    head: &StrataModel,
    worker1: &StrataModel,
    worker2: &StrataModel,
) -> Result<()> {
    let prompt: Vec<u32> = (0u32..14).map(|i| i * 9 + 17).collect();
    let vocab = full.geometry().n_vocab;
    let mut full_state = full.new_session_state()?;
    let mut h_state = head.new_session_state()?;
    let mut w1_state = worker1.new_session_state()?;
    let mut w2_state = worker2.new_session_state()?;

    let mut full_logits = vec![0.0f32; vocab];
    let mut shard_logits = vec![0.0f32; vocab];
    for &tok in &prompt {
        full.decode_token(&mut full_state, tok, &mut full_logits, None)?;
        let mut pkt = head.begin_shard_step(&mut h_state, tok, None)?;
        head.forward_layer_range_step(&mut h_state, 0..1, &mut pkt, None)?;
        worker1.forward_layer_range_step(&mut w1_state, 1..3, &mut pkt, None)?;
        worker2.forward_layer_range_step(&mut w2_state, 3..4, &mut pkt, None)?;
        head.finish_shard_step_lm_head(&mut h_state, &pkt, &mut shard_logits, None)?;
        let diff = max_abs_diff(&full_logits, &shard_logits);
        assert!(
            diff < MAX_ALLOWED_LOGIT_DIFF,
            "step prefill token {tok} max_diff={diff} >= {MAX_ALLOWED_LOGIT_DIFF}"
        );
    }

    let mut next_tok = argmax_token(&full_logits)?;
    assert_eq!(next_tok, argmax_token(&shard_logits)?);
    for step in 0..5 {
        full.decode_token(&mut full_state, next_tok, &mut full_logits, None)?;
        let mut pkt = head.begin_shard_step(&mut h_state, next_tok, None)?;
        head.forward_layer_range_step(&mut h_state, 0..1, &mut pkt, None)?;
        worker1.forward_layer_range_step(&mut w1_state, 1..3, &mut pkt, None)?;
        worker2.forward_layer_range_step(&mut w2_state, 3..4, &mut pkt, None)?;
        head.finish_shard_step_lm_head(&mut h_state, &pkt, &mut shard_logits, None)?;
        let diff = max_abs_diff(&full_logits, &shard_logits);
        assert!(
            diff < MAX_ALLOWED_LOGIT_DIFF,
            "decode step {step} max_diff={diff} >= {MAX_ALLOWED_LOGIT_DIFF}"
        );
        let shard_next = argmax_token(&shard_logits)?;
        assert_eq!(argmax_token(&full_logits)?, shard_next);
        next_tok = shard_next;
    }

    // Batched prefill (`forward_layer_range_batch`) + continuation decode parity.
    full_state.reset();
    h_state.reset();
    w1_state.reset();
    w2_state.reset();

    full.prefill_tokens(&mut full_state, &prompt, &mut full_logits, None)?;
    let mut batch_pkt = head.begin_shard_batch(&mut h_state, &prompt, None)?;
    head.forward_layer_range_batch(&mut h_state, 0..1, &mut batch_pkt, None)?;
    worker1.forward_layer_range_batch(&mut w1_state, 1..3, &mut batch_pkt, None)?;
    worker2.forward_layer_range_batch(&mut w2_state, 3..4, &mut batch_pkt, None)?;
    head.finish_shard_batch_lm_head(&mut h_state, &batch_pkt, &mut shard_logits, None)?;
    let batch_diff = max_abs_diff(&full_logits, &shard_logits);
    assert!(
        batch_diff < MAX_ALLOWED_LOGIT_DIFF,
        "batched prefill max_diff={batch_diff} >= {MAX_ALLOWED_LOGIT_DIFF}"
    );
    let tok_after_batch = argmax_token(&shard_logits)?;
    assert_eq!(argmax_token(&full_logits)?, tok_after_batch);

    full.decode_token(&mut full_state, tok_after_batch, &mut full_logits, None)?;
    let mut post_pkt = head.begin_shard_step(&mut h_state, tok_after_batch, None)?;
    head.forward_layer_range_step(&mut h_state, 0..1, &mut post_pkt, None)?;
    worker1.forward_layer_range_step(&mut w1_state, 1..3, &mut post_pkt, None)?;
    worker2.forward_layer_range_step(&mut w2_state, 3..4, &mut post_pkt, None)?;
    head.finish_shard_step_lm_head(&mut h_state, &post_pkt, &mut shard_logits, None)?;
    let post_diff = max_abs_diff(&full_logits, &shard_logits);
    assert!(
        post_diff < MAX_ALLOWED_LOGIT_DIFF,
        "post-batch decode max_diff={post_diff} >= {MAX_ALLOWED_LOGIT_DIFF}"
    );
    Ok(())
}

#[test]
fn l204_sliced_three_shard_pipeline_matches_full_model_and_auto_selects_resident_fast() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_dir = tmp.path().join("full");
    let head_dir = tmp.path().join("shard_head_0_1");
    let w1_dir = tmp.path().join("shard_worker_1_3");
    let w2_dir = tmp.path().join("shard_worker_3_4");

    let synth = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: SEED_Q3K,
        nvfp4_ple: false,
    };
    write_synthetic_strata_pack(&full_dir, synth).expect("write synthetic strata pack");

    let head_receipt = slice_local_strata_pack(
        &full_dir,
        &head_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )
    .expect("slice head 0..1");
    let w1_receipt = slice_local_strata_pack(
        &full_dir,
        &w1_dir,
        &StrataShardSliceOptions::for_role(1..3, false, false),
    )
    .expect("slice worker1 1..3");
    let w2_receipt = slice_local_strata_pack(
        &full_dir,
        &w2_dir,
        &StrataShardSliceOptions::for_role(3..4, false, false),
    )
    .expect("slice worker2 3..4");

    // Workers MUST NOT have ple-fp8.gguf on disk; head MUST have it.
    assert!(head_dir.join("ple-fp8.gguf").is_file());
    assert!(head_receipt.include_ple && head_receipt.ple_bytes > 0);
    assert!(
        !w1_dir.join("ple-fp8.gguf").exists(),
        "worker1 must NOT contain ple-fp8.gguf on disk"
    );
    assert!(
        !w2_dir.join("ple-fp8.gguf").exists(),
        "worker2 must NOT contain ple-fp8.gguf on disk"
    );
    assert_eq!(w1_receipt.ple_bytes, 0);
    assert_eq!(w2_receipt.ple_bytes, 0);

    // Zero weight duplication: sum of sliced experts.bin & latent_dense_q4.bin == unsliced full files.
    let full_experts_len = fs::metadata(full_dir.join("experts.bin"))
        .expect("full experts")
        .len();
    let full_du_q4_len = fs::metadata(full_dir.join("latent_dense_q4.bin"))
        .expect("full du_q4")
        .len();
    let full_skel_len = fs::metadata(full_dir.join("model-skeleton.gguf"))
        .expect("full skel")
        .len();
    assert_eq!(
        head_receipt.experts_bytes + w1_receipt.experts_bytes + w2_receipt.experts_bytes,
        full_experts_len,
        "sum of sliced experts.bin sizes must equal full experts.bin"
    );
    assert_eq!(
        head_receipt.du_bytes + w1_receipt.du_bytes + w2_receipt.du_bytes,
        full_du_q4_len,
        "sum of sliced latent_dense_q4.bin sizes must equal full latent_dense_q4.bin"
    );
    assert!(
        w1_receipt.skeleton_bytes < full_skel_len,
        "worker1 skeleton ({}) must be strictly smaller than full skeleton ({full_skel_len})",
        w1_receipt.skeleton_bytes
    );
    assert!(
        w2_receipt.skeleton_bytes < full_skel_len,
        "worker2 skeleton ({}) must be strictly smaller than full skeleton ({full_skel_len})",
        w2_receipt.skeleton_bytes
    );

    // Choose a tight explicit budget where the full pack (with PLE cache + full weights) resolves to
    // LowRamStream while worker shards (without PLE cache + smaller weights) resolve to ResidentFast!
    // Worker ResidentFast needs `worker_weights + session + 64 MiB workspace + 25% headroom`.
    // Full pack ResidentFast needs `full_weights + session + 128 MiB (64 MiB PLE + 64 MiB workspace) + 25% headroom`.
    // At `128 MiB` budget: `0.75 * 128 = 96 MiB` -> worker (~66 MiB) fits in ResidentFast, full (~131 MiB) -> LowRamStream!
    let tight_budget = 128 * MIB_BYTES;
    let full_under_tight = StrataModel::open(
        &full_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Q4,
            Some(tight_budget),
        ),
    )
    .expect("open full under tight budget");
    assert_eq!(
        full_under_tight.fit_plan().residency,
        ResolvedStrataResidency::LowRamStream,
        "full pack must select LowRamStream under tight budget"
    );

    let w1_tight = StrataModel::open(
        &w1_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            Some(tight_budget),
        ),
    )
    .expect("open worker1 under tight budget");
    let w2_tight = StrataModel::open(
        &w2_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            Some(tight_budget),
        ),
    )
    .expect("open worker2 under tight budget");
    assert_eq!(
        w1_tight.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast,
        "sliced worker1 must auto-select ResidentFast under tight budget"
    );
    assert_eq!(
        w2_tight.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast,
        "sliced worker2 must auto-select ResidentFast under tight budget"
    );

    // Open all 3 shards with realistic phone-like explicit budget (6 GiB) and verify ResidentFast!
    let phone_budget = Some(6 * GIB_BYTES);
    let head = StrataModel::open(
        &head_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            phone_budget,
        ),
    )
    .expect("open head shard");
    let worker1 = StrataModel::open(
        &w1_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            phone_budget,
        ),
    )
    .expect("open worker1 shard");
    let worker2 = StrataModel::open(
        &w2_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            phone_budget,
        ),
    )
    .expect("open worker2 shard");
    assert_eq!(
        head.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );
    assert_eq!(
        worker1.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );
    assert_eq!(
        worker2.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );
    assert!(head.has_resident_lm_head());
    assert!(!worker1.has_resident_lm_head());
    assert!(!worker2.has_resident_lm_head());

    let full = StrataModel::open(
        &full_dir,
        open_opts_with_budget(StrataResidencyMode::ResidentFast, StrataDuChoice::Q4, None),
    )
    .expect("open unsliced full reference model");

    assert_three_shard_step_and_batch_parity(&full, &head, &worker1, &worker2)
        .expect("three-shard step and batch parity");
}

#[test]
fn l204_coordinator_zero_layer_slice_and_nvfp4_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_dir = tmp.path().join("full_nvfp4");
    let coord_dir = tmp.path().join("coord_0_0");
    let all_worker_dir = tmp.path().join("worker_0_4");

    let synth = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Nvfp4,
        seed: SEED_NVFP4,
        nvfp4_ple: true,
    };
    write_synthetic_strata_pack(&full_dir, synth).expect("write NVFP4 synthetic pack");

    let coord_receipt = slice_local_strata_pack(
        &full_dir,
        &coord_dir,
        &StrataShardSliceOptions::for_role(0..0, true, true),
    )
    .expect("slice coordinator 0..0");
    assert_eq!(coord_receipt.experts_bytes, 0);
    assert_eq!(coord_receipt.du_bytes, 0);
    assert!(coord_receipt.include_head_io);
    assert!(coord_receipt.include_ple && coord_receipt.ple_bytes > 0);
    assert_eq!(
        fs::metadata(coord_dir.join("experts.bin"))
            .expect("coord experts")
            .len(),
        0
    );
    assert_eq!(
        fs::metadata(coord_dir.join("latent_dense_q4.bin"))
            .expect("coord du")
            .len(),
        0
    );

    let worker_receipt = slice_local_strata_pack(
        &full_dir,
        &all_worker_dir,
        &StrataShardSliceOptions::for_role(0..4, false, false),
    )
    .expect("slice all-layer worker 0..4");
    assert!(!all_worker_dir.join("ple-fp8.gguf").exists());
    assert_eq!(worker_receipt.ple_bytes, 0);

    let coord = StrataModel::open(
        &coord_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            Some(6 * GIB_BYTES),
        ),
    )
    .expect("open coordinator 0..0 shard");
    assert_eq!(
        coord.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );
    assert_eq!(coord.expert_format(), StrataExpertFormat::Nvfp4);

    let worker = StrataModel::open(
        &all_worker_dir,
        open_opts_with_budget(
            StrataResidencyMode::Auto,
            StrataDuChoice::Auto,
            Some(6 * GIB_BYTES),
        ),
    )
    .expect("open worker 0..4 shard");
    assert_eq!(
        worker.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );

    let full = StrataModel::open(
        &full_dir,
        open_opts_with_budget(StrataResidencyMode::ResidentFast, StrataDuChoice::Q4, None),
    )
    .expect("open full NVFP4 model");

    let vocab = full.geometry().n_vocab;
    let mut full_st = full.new_session_state().expect("full st");
    let mut coord_st = coord.new_session_state().expect("coord st");
    let mut worker_st = worker.new_session_state().expect("worker st");
    let mut full_logits = vec![0.0f32; vocab];
    let mut split_logits = vec![0.0f32; vocab];

    for tok in [19u32, 42, 77, 105, 13] {
        full.decode_token(&mut full_st, tok, &mut full_logits, None)
            .expect("full decode");
        let mut pkt = coord
            .begin_shard_step(&mut coord_st, tok, None)
            .expect("coord begin");
        worker
            .forward_layer_range_step(&mut worker_st, 0..4, &mut pkt, None)
            .expect("worker 0..4");
        coord
            .finish_shard_step_lm_head(&mut coord_st, &pkt, &mut split_logits, None)
            .expect("coord finish");
        let diff = max_abs_diff(&full_logits, &split_logits);
        assert!(
            diff < MAX_ALLOWED_LOGIT_DIFF,
            "coordinator+NVFP4 worker max_diff={diff} >= {MAX_ALLOWED_LOGIT_DIFF}"
        );
    }

    // Coordinator must fail loudly if asked to execute any transformer layer.
    let mut dummy_pkt = coord
        .begin_shard_step(&mut coord_st, 5, None)
        .expect("coord begin dummy");
    let layer_err = coord
        .forward_layer_range_step(&mut coord_st, 0..1, &mut dummy_pkt, None)
        .expect_err("coordinator executing layer 0 must fail loudly");
    assert!(
        matches!(layer_err, Error::Config(_)),
        "expected Error::Config, got {layer_err:?}"
    );
}

#[test]
fn l204_fail_loud_guards_reject_out_of_range_layers_head_ops_corrupt_manifest_and_in_place() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_dir = tmp.path().join("full");
    let head_dir = tmp.path().join("head_0_1");
    let worker_dir = tmp.path().join("worker_1_3");

    write_synthetic_strata_pack(
        &full_dir,
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_Q3K,
            nvfp4_ple: false,
        },
    )
    .expect("write fixture");

    // 1. In-place slicing (src_dir == dst_dir) MUST fail loudly.
    let in_place_err = slice_local_strata_pack(
        &full_dir,
        &full_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )
    .expect_err("in-place slice must fail");
    assert!(
        matches!(in_place_err, Error::Config(_)),
        "expected Error::Config for in-place slice, got {in_place_err:?}"
    );

    slice_local_strata_pack(
        &full_dir,
        &head_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )
    .expect("slice head");
    slice_local_strata_pack(
        &full_dir,
        &worker_dir,
        &StrataShardSliceOptions::for_role(1..3, false, false),
    )
    .expect("slice worker");

    let head = StrataModel::open(
        &head_dir,
        open_opts_with_budget(StrataResidencyMode::Auto, StrataDuChoice::Auto, None),
    )
    .expect("open head");
    let worker = StrataModel::open(
        &worker_dir,
        open_opts_with_budget(StrataResidencyMode::Auto, StrataDuChoice::Auto, None),
    )
    .expect("open worker");

    let mut h_st = head.new_session_state().expect("h_st");
    let mut w_st = worker.new_session_state().expect("w_st");
    let vocab = head.geometry().n_vocab;
    let mut logits = vec![0.0f32; vocab];

    // 2. Executing layer 2 on head 0..1 MUST return Err(Error::Config).
    let mut pkt = head
        .begin_shard_step(&mut h_st, 11, None)
        .expect("head begin");
    let oob_step = head
        .forward_layer_range_step(&mut h_st, 2..3, &mut pkt, None)
        .expect_err("layer 2 on head 0..1 must fail");
    assert!(
        matches!(oob_step, Error::Config(_)),
        "expected Error::Config for out-of-range step, got {oob_step:?}"
    );
    let mut batch_pkt = head
        .begin_shard_batch(&mut h_st, &[11, 12], None)
        .expect("head begin batch");
    let oob_batch = head
        .forward_layer_range_batch(&mut h_st, 2..3, &mut batch_pkt, None)
        .expect_err("batch layer 2 on head 0..1 must fail");
    assert!(
        matches!(oob_batch, Error::Config(_)),
        "expected Error::Config for out-of-range batch, got {oob_batch:?}"
    );

    // 3. Calling begin_shard_step / begin_shard_batch / finish_shard_* on worker 1..3 MUST return Err(Error::Config).
    let worker_begin = worker
        .begin_shard_step(&mut w_st, 11, None)
        .expect_err("begin_shard_step on worker must fail");
    assert!(
        matches!(worker_begin, Error::Config(_)),
        "expected Error::Config, got {worker_begin:?}"
    );
    let worker_begin_batch = worker
        .begin_shard_batch(&mut w_st, &[11, 12], None)
        .expect_err("begin_shard_batch on worker must fail");
    assert!(
        matches!(worker_begin_batch, Error::Config(_)),
        "expected Error::Config, got {worker_begin_batch:?}"
    );
    let worker_finish = worker
        .finish_shard_step_lm_head(&mut w_st, &pkt, &mut logits, None)
        .expect_err("finish_shard_step_lm_head on worker must fail");
    assert!(
        matches!(worker_finish, Error::Config(_)),
        "expected Error::Config, got {worker_finish:?}"
    );
    let worker_finish_batch = worker
        .finish_shard_batch_lm_head(&mut w_st, &batch_pkt, &mut logits, None)
        .expect_err("finish_shard_batch_lm_head on worker must fail");
    assert!(
        matches!(worker_finish_batch, Error::Config(_)),
        "expected Error::Config, got {worker_finish_batch:?}"
    );
    let head_full_decode = head
        .decode_token(&mut h_st, 11, &mut logits, None)
        .expect_err("full decode_token on partial head 0..1 must fail");
    assert!(
        matches!(head_full_decode, Error::Config(_)),
        "expected Error::Config, got {head_full_decode:?}"
    );

    // 4. Corrupting strata_shard.json format_version MUST fail loudly.
    let manifest_path = worker_dir.join(FILE_STRATA_SHARD_MANIFEST);
    let mut bad_manifest: StrataShardManifest =
        serde_json::from_slice(&fs::read(&manifest_path).expect("read manifest"))
            .expect("parse manifest");
    bad_manifest.format_version = 99;
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&bad_manifest).expect("serialize bad manifest"),
    )
    .expect("write bad manifest");
    let bad_ver_err = StrataModel::open(
        &worker_dir,
        open_opts_with_budget(StrataResidencyMode::Auto, StrataDuChoice::Auto, None),
    )
    .expect_err("unsupported format_version must fail");
    assert!(
        matches!(bad_ver_err, Error::Config(_)),
        "expected Error::Config for unsupported format_version, got {bad_ver_err:?}"
    );

    // 5. Corrupt JSON in strata_shard.json MUST fail loudly.
    fs::write(&manifest_path, b"{not valid json").expect("write corrupt json");
    let corrupt_err = StrataModel::open(
        &worker_dir,
        open_opts_with_budget(StrataResidencyMode::Auto, StrataDuChoice::Auto, None),
    )
    .expect_err("corrupt strata_shard.json must fail");
    assert!(
        matches!(corrupt_err, Error::Config(_)),
        "expected Error::Config for corrupt JSON, got {corrupt_err:?}"
    );
}

#[test]
fn l204_remote_byte_source_slice_matches_local_slice_byte_for_byte() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let full_dir = tmp.path().join("full");
    let local_head = tmp.path().join("local_head_0_1");
    let remote_head = tmp.path().join("remote_head_0_1");
    let local_worker = tmp.path().join("local_worker_1_3");
    let remote_worker = tmp.path().join("remote_worker_1_3");

    let synth = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: SEED_Q3K,
        nvfp4_ple: false,
    };
    write_synthetic_strata_pack(&full_dir, synth).expect("write local fixture");
    let remote_sources = build_remote_slice_sources(synth).expect("build remote slice sources");

    let head_opts = StrataShardSliceOptions {
        layer_range: 0..1,
        include_head_io: true,
        include_ple: true,
        prefer_q4_du: true,
        hardlink_ple: false,
    };
    let worker_opts = StrataShardSliceOptions::for_role(1..3, false, false);

    let local_head_rcpt =
        slice_local_strata_pack(&full_dir, &local_head, &head_opts).expect("local head slice");
    let remote_head_rcpt =
        slice_remote_strata_pack_from_sources(&remote_sources, &remote_head, &head_opts)
            .expect("remote head slice");
    assert_eq!(
        local_head_rcpt.skeleton_bytes,
        remote_head_rcpt.skeleton_bytes
    );
    assert_eq!(
        local_head_rcpt.experts_bytes,
        remote_head_rcpt.experts_bytes
    );
    assert_eq!(local_head_rcpt.du_bytes, remote_head_rcpt.du_bytes);
    assert_eq!(local_head_rcpt.ple_bytes, remote_head_rcpt.ple_bytes);
    assert_eq!(local_head_rcpt.kept_tensors, remote_head_rcpt.kept_tensors);
    assert_files_byte_identical(
        &local_head,
        &remote_head,
        &[
            "experts.bin",
            "latent_dense_q4.bin",
            "model-skeleton.gguf",
            "native_experts.txt",
            "ple-fp8.gguf",
            FILE_STRATA_SHARD_MANIFEST,
        ],
    )
    .expect("head files byte-identical");

    let local_worker_rcpt = slice_local_strata_pack(&full_dir, &local_worker, &worker_opts)
        .expect("local worker slice");
    let remote_worker_rcpt =
        slice_remote_strata_pack_from_sources(&remote_sources, &remote_worker, &worker_opts)
            .expect("remote worker slice");
    assert_eq!(
        local_worker_rcpt.skeleton_bytes,
        remote_worker_rcpt.skeleton_bytes
    );
    assert_eq!(
        local_worker_rcpt.experts_bytes,
        remote_worker_rcpt.experts_bytes
    );
    assert_eq!(local_worker_rcpt.du_bytes, remote_worker_rcpt.du_bytes);
    assert_eq!(local_worker_rcpt.ple_bytes, 0);
    assert_eq!(remote_worker_rcpt.ple_bytes, 0);
    assert!(!remote_worker.join("ple-fp8.gguf").exists());
    assert_files_byte_identical(
        &local_worker,
        &remote_worker,
        &[
            "experts.bin",
            "latent_dense_q4.bin",
            "model-skeleton.gguf",
            "native_experts.txt",
            FILE_STRATA_SHARD_MANIFEST,
        ],
    )
    .expect("worker files byte-identical");
}
