// verification-level: V5
//! Gate R behavioral parity, regression, and live empirical Strata MTP verification tests
//! for L205 Strata optimizations:
//! 1. Heterogeneous big.LITTLE (`Tensor G2`) thread auto-resolution & explicit `--threads` guard.
//! 2. UMA small-matrix `shared_expert` skip + pre-compile WGSL bypass under `StrataGpuPolicy::Auto`.
//! 3. Vectorized `f32`/`bf16`/`q8_0` shard wire codecs + post-PLE `ple_emb` wire stripping.
//! 4. Layer-major batched `forward_layer_range_speculative_batch` (exact GDN/QSA/PLE rollback) +
//!    single-pass batched `finish_shard_batch_lm_head`.
//! 5. Native `mtp/` directory loader (`dense.txt`/`dense.bin`/2-bit `experts.bin`/`draft_vocab.bin`),
//!    head-only shard slicing, and live empirical Strata pack top-1 draft match verification.

use std::{fmt::Write as _, fs, path::Path};

use flm_common::{
    Error, Result,
    memory_budget::{MIB_BYTES, StrataDuChoice, StrataResidencyMode},
    parallelism::CpuTopology,
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    StrataExpertFormat, StrataGeometry, StrataGpuPolicy, StrataModel, StrataModelOpenOptions,
    StrataMtpHead, StrataMtpState, StrataShardActivationPacket, StrataShardSliceOptions,
    SyntheticStrataOptions,
    forward::{
        StrataShardBatchPacket, WIRE_DTYPE_BF16, WIRE_DTYPE_F32, WIRE_DTYPE_Q8_0,
        resolve_strata_resident_auto_threads,
    },
    mtp::{
        DraftVocabTable, NativeMtpCrumbLaw, NativeMtpFusionMode, NativeMtpLoadOptions,
        STRATA_MTP_DENSE_BIN, STRATA_MTP_DENSE_TXT, STRATA_MTP_DRAFT_VOCAB_BIN,
        STRATA_MTP_EXPERTS_BIN, STRATA_MTP_NATIVE_DIR,
    },
    session::argmax_tie_lowest,
    slice_local_strata_pack, write_synthetic_strata_pack,
};
use flm_quant::strata::{
    STRATA_TYPE_BF16, STRATA_TYPE_F32, STRATA_TYPE_Q8_0, strata_type_row_bytes,
};

const SEED_SPEC: u64 = 0x2050_C0DE_0001;
const PIXEL_FOLD_TOTAL_MIB: u64 = 11_980;
const PIXEL_FOLD_AVAIL_MIB: u64 = 7_400;
const TEST_CTX_LEN: usize = 256;
const MAX_STEP_PARITY_DIFF: f32 = 1.0e-5;
const MAX_BATCH_PARITY_DIFF: f32 = 2.5e-3;
const ENV_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
const ENV_STRATA_PACK_DIR: &str = "FLM_TEST_STRATA_PACK_DIR";
const LIVE_MTP_PROMPT: &str = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const LIVE_MTP_STEPS: usize = 8;
const MIN_REQUIRED_MTP_TOP1_MATCHES: usize = 4;
const CRUMBS_PER_BYTE: usize = 4;
const MTP_EXPERT_GROUP_ELEMS: usize = 64;
const BYTES_PER_F16: usize = 2;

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

fn open_opts_cpu(residency_mode: StrataResidencyMode) -> StrataModelOpenOptions {
    StrataModelOpenOptions {
        device_profile: pixel_fold_profile(),
        residency_mode,
        du_choice: StrataDuChoice::Q4,
        requested_context_len: TEST_CTX_LEN,
        explicit_memory_budget_bytes: None,
        gpu_device: None,
        gpu_policy: StrataGpuPolicy::Disabled,
    }
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "slice length mismatch");
    lhs.iter().zip(rhs.iter()).fold(0.0_f32, |acc, (&a, &b)| {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite value: {a} vs {b}"
        );
        acc.max((a - b).abs())
    })
}

fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> f64 {
    assert_eq!(lhs.len(), rhs.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        let fa = f64::from(a);
        let fb = f64::from(b);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

#[test]
fn l205_heterogeneous_big_little_thread_auto_resolution_never_clobbers_override() {
    // Pixel Fold Tensor G2: 8 physical cores, 4 performance cores (2x X2 + 2x A710 + 4x A510).
    let tensor_g2 = CpuTopology::from_counts_with_performance(8, 8, 4, 1);
    assert_eq!(
        resolve_strata_resident_auto_threads(&tensor_g2, 4, 4, false),
        None,
        "Tensor G2 default pool (4) must NEVER expand onto 4 A510 efficiency cores"
    );
    assert_eq!(
        resolve_strata_resident_auto_threads(&tensor_g2, 4, 2, false),
        None,
        "explicit --threads 2 on Tensor G2 must NEVER be clobbered"
    );

    // Homogeneous 64-core Zen 4 desktop (128 logical, 64 physical, 64 performance, 8 CCDs).
    let zen4 = CpuTopology::from_counts_with_performance(128, 64, 64, 8);
    assert_eq!(
        resolve_strata_resident_auto_threads(&zen4, 32, 32, false),
        Some(64),
        "default 32-worker pool on 64-core homogeneous desktop should expand to 64 perf cores"
    );
    assert_eq!(
        resolve_strata_resident_auto_threads(&zen4, 32, 8, false),
        None,
        "explicit --threads 8 on desktop must NEVER be clobbered"
    );
    assert_eq!(
        resolve_strata_resident_auto_threads(&zen4, 32, 32, true),
        None,
        "FLM_CPU_THREADS env override must NEVER be clobbered"
    );
    assert_eq!(
        resolve_strata_resident_auto_threads(&zen4, 32, 64, false),
        None,
        "already-expanded 64-worker pool needs no reconfiguration"
    );
}

#[test]
fn l205_vectorized_wire_codecs_roundtrip_and_post_ple_stripping() -> Result<()> {
    // 1. Vectorized f32 / bf16 / q8_0 roundtrip on 145B-sized & odd-sized frames.
    let res: Vec<f32> = (0..10_240u16)
        .map(|i| (f32::from(i) * 0.017).sin() * 4.25)
        .collect();
    let ple: Vec<f32> = (0..2_560u16)
        .map(|i| (f32::from(i) * 0.031).cos() * 0.6)
        .collect();
    let pkt = StrataShardActivationPacket {
        pos: 19,
        residual_hc: res.clone(),
        ple_emb: ple.clone(),
    };

    let f32_wire = pkt.encode_wire_f32()?;
    assert_eq!(f32_wire[4], WIRE_DTYPE_F32);
    let dec_f32 = StrataShardActivationPacket::decode_wire(&f32_wire)?;
    assert_eq!(dec_f32, pkt);

    let bf16_wire = pkt.encode_wire_bf16()?;
    assert_eq!(bf16_wire[4], WIRE_DTYPE_BF16);
    let dec_bf16 = StrataShardActivationPacket::decode_wire(&bf16_wire)?;
    assert!(cosine_similarity(&res, &dec_bf16.residual_hc) > 0.99999);
    assert!(cosine_similarity(&ple, &dec_bf16.ple_emb) > 0.99999);

    let q8_wire = pkt.encode_wire_q8_0()?;
    assert_eq!(q8_wire[4], WIRE_DTYPE_Q8_0);
    let dec_q8 = StrataShardActivationPacket::decode_wire(&q8_wire)?;
    assert!(cosine_similarity(&res, &dec_q8.residual_hc) > 0.9999);
    assert!(cosine_similarity(&ple, &dec_q8.ple_emb) > 0.9999);

    // Odd non-multiple-of-32 + NaN/Inf rejection.
    let odd_batch = StrataShardBatchPacket {
        start_pos: 5,
        batch_tokens: 3,
        hc_dim: 17,
        ple_dim: 7,
        residual_hc: (0..51u16).map(|i| f32::from(i) * 0.25 - 6.0).collect(),
        ple_emb: vec![0.0_f32; 21],
    };
    let odd_q8 = StrataShardBatchPacket::decode_wire(&odd_batch.encode_wire_q8_0()?)?;
    assert_eq!(odd_q8.ple_emb, vec![0.0_f32; 21]);
    assert!(cosine_similarity(&odd_batch.residual_hc, &odd_q8.residual_hc) > 0.9999);

    let inf_pkt = StrataShardActivationPacket {
        pos: 0,
        residual_hc: vec![f32::INFINITY; 32],
        ple_emb: Vec::new(),
    };
    assert!(inf_pkt.encode_wire_q8_0().is_err());

    // 2. Post-PLE wire stripping on 3-shard synthetic pipeline (`ple.layers == [1]`).
    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    let full_dir = tmp.path().join("full");
    let head_dir = tmp.path().join("head_0_1");
    let w1_dir = tmp.path().join("w1_1_3");
    let w2_dir = tmp.path().join("w2_3_4");
    write_synthetic_strata_pack(
        &full_dir,
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_SPEC,
            nvfp4_ple: false,
        },
    )?;
    slice_local_strata_pack(
        &full_dir,
        &head_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )?;
    slice_local_strata_pack(
        &full_dir,
        &w1_dir,
        &StrataShardSliceOptions::for_role(1..3, false, false),
    )?;
    slice_local_strata_pack(
        &full_dir,
        &w2_dir,
        &StrataShardSliceOptions::for_role(3..4, false, false),
    )?;

    let full = StrataModel::open(&full_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let head = StrataModel::open(&head_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let w1 = StrataModel::open(&w1_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let w2 = StrataModel::open(&w2_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let h = full.geometry().n_embd;
    let vocab = full.geometry().n_vocab;
    assert_eq!(full.geometry().ple.layers, vec![1]);

    let prompt = [7u32, 13, 19, 23, 29, 31];
    let mut full_st = full.new_session_state()?;
    let mut full_logits = vec![0.0_f32; vocab];
    full.prefill_tokens(&mut full_st, &prompt, &mut full_logits, None)?;

    let mut h_st = head.new_session_state()?;
    let mut w1_st = w1.new_session_state()?;
    let mut w2_st = w2.new_session_state()?;
    let mut pkt = head.begin_shard_batch(&mut h_st, &prompt, None)?;
    assert_eq!(pkt.ple_dim, h);
    let wire_before = pkt.encode_wire_q8_0()?.len();

    head.forward_layer_range_batch(&mut h_st, 0..1, &mut pkt, None)?;
    assert_eq!(pkt.ple_dim, h, "PLE must stay attached before layer 1 runs");

    // Negative check: stripped packet entering layer 1..3 MUST fail loudly.
    let mut bad_stripped = pkt.clone();
    bad_stripped.ple_emb.clear();
    bad_stripped.ple_dim = 0;
    assert!(
        w1.forward_layer_range_batch(&mut w1_st, 1..3, &mut bad_stripped, None)
            .is_err()
    );

    w1.forward_layer_range_batch(&mut w1_st, 1..3, &mut pkt, None)?;
    assert_eq!(
        pkt.ple_dim, 0,
        "PLE must be stripped once layer 1 completes"
    );
    assert_eq!(pkt.ple_emb.len(), 0);
    let wire_after = pkt.encode_wire_q8_0()?.len();
    assert!(
        wire_after * 100 < wire_before * 85,
        "post-PLE stripping must save >=15% wire bytes ({wire_after} vs {wire_before})"
    );

    w2.forward_layer_range_batch(&mut w2_st, 3..4, &mut pkt, None)?;
    let mut shard_logits = vec![0.0_f32; vocab];
    head.finish_shard_batch_lm_head(&mut h_st, &pkt, &mut shard_logits, None)?;
    assert!(max_abs_diff(&full_logits, &shard_logits) < MAX_STEP_PARITY_DIFF);
    Ok(())
}

#[test]
fn l205_batched_speculative_verify_and_lm_head_rollback_parity() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    let full_dir = tmp.path().join("full");
    let head_dir = tmp.path().join("head_0_1");
    let w1_dir = tmp.path().join("w1_1_3");
    let w2_dir = tmp.path().join("w2_3_4");
    write_synthetic_strata_pack(
        &full_dir,
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_SPEC ^ 0x1234,
            nvfp4_ple: false,
        },
    )?;
    slice_local_strata_pack(
        &full_dir,
        &head_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )?;
    slice_local_strata_pack(
        &full_dir,
        &w1_dir,
        &StrataShardSliceOptions::for_role(1..3, false, false),
    )?;
    slice_local_strata_pack(
        &full_dir,
        &w2_dir,
        &StrataShardSliceOptions::for_role(3..4, false, false),
    )?;

    let full = StrataModel::open(&full_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let head = StrataModel::open(&head_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let head_lowram =
        StrataModel::open(&head_dir, open_opts_cpu(StrataResidencyMode::LowRamStream))?;
    let w1 = StrataModel::open(&w1_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let w2 = StrataModel::open(&w2_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let vocab = full.geometry().n_vocab;

    let prompt = [5u32, 9, 14, 21, 33, 41];
    let spec_batch = [11u32, 17, 25, 37];
    let follow_toks = [43u32, 51];

    // 1. Reference single-token decode path & reference rollback branches for every k in 1..=4.
    let mut ref_st = full.new_session_state()?;
    let mut ref_prefill = vec![0.0_f32; vocab];
    for &t in &prompt {
        full.decode_token(&mut ref_st, t, &mut ref_prefill, None)?;
    }
    let mut ref_batch_logits = vec![0.0_f32; spec_batch.len() * vocab];
    let mut ref_follow_after_k: Vec<Vec<f32>> = Vec::new();
    for (ti, &tok) in spec_batch.iter().enumerate() {
        let dst = &mut ref_batch_logits[ti * vocab..(ti + 1) * vocab];
        full.decode_token(&mut ref_st, tok, dst, None)?;
        // Record what happens if we branch from `k = ti + 1` with `follow_toks`.
        let mut branch_st = full.new_session_state()?;
        let mut branch_lg = vec![0.0_f32; vocab];
        for &pt in &prompt {
            full.decode_token(&mut branch_st, pt, &mut branch_lg, None)?;
        }
        for &st_tok in &spec_batch[..=ti] {
            full.decode_token(&mut branch_st, st_tok, &mut branch_lg, None)?;
        }
        for &ft in &follow_toks {
            full.decode_token(&mut branch_st, ft, &mut branch_lg, None)?;
        }
        ref_follow_after_k.push(branch_lg);
    }

    // 2. Sharded pipeline: prefill prompt, then run layer-major `forward_layer_range_speculative_batch`.
    let mut h_st = head.new_session_state()?;
    let mut w1_st = w1.new_session_state()?;
    let mut w2_st = w2.new_session_state()?;
    let mut pf_pkt = head.begin_shard_batch(&mut h_st, &prompt, None)?;
    head.forward_layer_range_batch(&mut h_st, 0..1, &mut pf_pkt, None)?;
    w1.forward_layer_range_batch(&mut w1_st, 1..3, &mut pf_pkt, None)?;
    w2.forward_layer_range_batch(&mut w2_st, 3..4, &mut pf_pkt, None)?;

    let mut prev_steps = Vec::new();
    let mut spec_pkt =
        head.begin_shard_speculative_batch(&mut h_st, &spec_batch, &mut prev_steps)?;
    assert_eq!(prev_steps.len(), spec_batch.len());

    let mut h_snaps = Vec::new();
    let mut w1_snaps = Vec::new();
    let mut w2_snaps = Vec::new();
    head.forward_layer_range_speculative_batch(&mut h_st, 0..1, &mut spec_pkt, &mut h_snaps)?;
    assert_eq!(spec_pkt.ple_dim, full.geometry().n_embd);
    w1.forward_layer_range_speculative_batch(&mut w1_st, 1..3, &mut spec_pkt, &mut w1_snaps)?;
    assert_eq!(
        spec_pkt.ple_dim, 0,
        "speculative batch must strip PLE after layer 1"
    );
    w2.forward_layer_range_speculative_batch(&mut w2_st, 3..4, &mut spec_pkt, &mut w2_snaps)?;

    assert_eq!(h_snaps.len(), spec_batch.len());
    assert_eq!(w1_snaps.len(), spec_batch.len());
    assert_eq!(w2_snaps.len(), spec_batch.len());
    for ti in 0..spec_batch.len() {
        let want_pos = prompt.len() + ti + 1;
        assert_eq!(h_snaps[ti].pos, want_pos);
        assert_eq!(w1_snaps[ti].pos, want_pos);
        assert_eq!(w2_snaps[ti].pos, want_pos);
    }

    // 3. Single-pass batched `finish_shard_batch_lm_head` parity (ResidentFast AND LowRamStream).
    let mut batched_logits = vec![0.0_f32; spec_batch.len() * vocab];
    head.finish_shard_batch_lm_head(&mut h_st, &spec_pkt, &mut batched_logits, None)?;
    for ti in 0..spec_batch.len() {
        let got = &batched_logits[ti * vocab..(ti + 1) * vocab];
        let want = &ref_batch_logits[ti * vocab..(ti + 1) * vocab];
        let diff = max_abs_diff(got, want);
        assert!(
            diff < MAX_BATCH_PARITY_DIFF,
            "batched speculative token {ti} diff={diff} >= {MAX_BATCH_PARITY_DIFF}"
        );
        assert_eq!(argmax_tie_lowest(got), argmax_tie_lowest(want));
    }

    let mut lowram_st = head_lowram.new_session_state()?;
    let mut lowram_logits = vec![0.0_f32; spec_batch.len() * vocab];
    head_lowram.finish_shard_batch_lm_head(&mut lowram_st, &spec_pkt, &mut lowram_logits, None)?;
    assert!(
        max_abs_diff(&batched_logits, &lowram_logits) < MAX_STEP_PARITY_DIFF,
        "LowRamStream batched LM head must match ResidentFast batched LM head"
    );

    // 4. Verify rollback to EVERY k in 4, 3, 2, 1 (monotone backward truncation so O(1) QSA
    //    bookmarks retain unmodified prefix KV cells) restores exact GDN, QSA, and PLE state!
    for k in (1..=spec_batch.len()).rev() {
        let idx = k - 1;
        head.restore_range_snapshot(&mut h_st, &h_snaps[idx]);
        head.restore_head_ple_prev_tokens(&mut h_st, &prev_steps[idx]);
        w1.restore_range_snapshot(&mut w1_st, &w1_snaps[idx]);
        w2.restore_range_snapshot(&mut w2_st, &w2_snaps[idx]);
        assert_eq!(h_st.position(), prompt.len() + k);
        assert_eq!(w1_st.position(), prompt.len() + k);
        assert_eq!(w2_st.position(), prompt.len() + k);

        let mut cont_logits = vec![0.0_f32; vocab];
        for &ft in &follow_toks {
            let mut step_pkt = head.begin_shard_step(&mut h_st, ft, None)?;
            head.forward_layer_range_step(&mut h_st, 0..1, &mut step_pkt, None)?;
            w1.forward_layer_range_step(&mut w1_st, 1..3, &mut step_pkt, None)?;
            w2.forward_layer_range_step(&mut w2_st, 3..4, &mut step_pkt, None)?;
            head.finish_shard_step_lm_head(&mut h_st, &step_pkt, &mut cont_logits, None)?;
        }
        let diff = max_abs_diff(&cont_logits, &ref_follow_after_k[idx]);
        assert!(
            diff < MAX_BATCH_PARITY_DIFF,
            "rollback to k={k} continuation max_diff={diff} >= {MAX_BATCH_PARITY_DIFF}"
        );
        assert_eq!(
            argmax_tie_lowest(&cont_logits),
            argmax_tie_lowest(&ref_follow_after_k[idx]),
            "rollback to k={k} continuation argmax mismatch"
        );
    }
    Ok(())
}

fn synthetic_native_mtp_dense_specs(
    geom: &StrataGeometry,
) -> Vec<(&'static str, &'static str, u32, usize, usize)> {
    let h = geom.n_embd;
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    let ikd = geom.idx_key_dim;
    let idx_qk_rows = geom.idx_q_heads * ikd + ikd;
    let sff = geom.n_ff_shared;
    let n_exp = geom.n_expert;

    vec![
        ("fc_embedding.weight", "q8_0", STRATA_TYPE_Q8_0, h, h),
        ("fc_hidden.weight", "q8_0", STRATA_TYPE_Q8_0, h, h),
        (
            "hyper_connection_mixer.hc_norm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            hcd,
        ),
        (
            "hyper_connection_mixer.input_mix_weight_down.weight",
            "bf16",
            STRATA_TYPE_BF16,
            lr,
            hcd,
        ),
        (
            "hyper_connection_mixer.input_mix_weight_up.weight",
            "bf16",
            STRATA_TYPE_BF16,
            hcd,
            lr,
        ),
        (
            "attn_hyper_connection.block_inject_weight.weight",
            "bf16",
            STRATA_TYPE_BF16,
            geom.hc_count,
            hcd,
        ),
        (
            "attn_hyper_connection.hc_norm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            hcd,
        ),
        (
            "attn_hyper_connection.input_mix_weight_down.weight",
            "bf16",
            STRATA_TYPE_BF16,
            lr,
            hcd,
        ),
        (
            "attn_hyper_connection.input_mix_weight_up.weight",
            "bf16",
            STRATA_TYPE_BF16,
            hcd,
            lr,
        ),
        ("mlp.gate.weight", "bf16", STRATA_TYPE_BF16, n_exp, h),
        (
            "mlp.shared_expert.down_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            h,
            sff,
        ),
        (
            "mlp.shared_expert.gate_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            sff,
            h,
        ),
        (
            "mlp.shared_expert.up_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            sff,
            h,
        ),
        (
            "mlp.shared_expert_gate.weight",
            "bf16",
            STRATA_TYPE_BF16,
            1,
            h,
        ),
        (
            "mlp_hyper_connection.block_inject_weight.weight",
            "bf16",
            STRATA_TYPE_BF16,
            geom.hc_count,
            hcd,
        ),
        (
            "mlp_hyper_connection.hc_norm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            hcd,
        ),
        (
            "mlp_hyper_connection.input_mix_weight_down.weight",
            "bf16",
            STRATA_TYPE_BF16,
            lr,
            hcd,
        ),
        (
            "mlp_hyper_connection.input_mix_weight_up.weight",
            "bf16",
            STRATA_TYPE_BF16,
            hcd,
            lr,
        ),
        (
            "self_attn.indexer.index_qk_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            idx_qk_rows,
            h,
        ),
        (
            "self_attn.indexer.k_layernorm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            ikd,
        ),
        (
            "self_attn.indexer.q_layernorm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            ikd,
        ),
        (
            "self_attn.k_norm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            geom.head_dim,
        ),
        (
            "self_attn.k_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            kv_dim,
            h,
        ),
        (
            "self_attn.o_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            h,
            q_dim,
        ),
        (
            "self_attn.q_norm.weight",
            "f32",
            STRATA_TYPE_F32,
            1,
            geom.head_dim,
        ),
        (
            "self_attn.q_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            2 * q_dim,
            h,
        ),
        (
            "self_attn.v_proj.weight",
            "q8_0",
            STRATA_TYPE_Q8_0,
            kv_dim,
            h,
        ),
        ("pre_fc_norm_embedding.weight", "f32", STRATA_TYPE_F32, 1, h),
        ("pre_fc_norm_hidden.weight", "f32", STRATA_TYPE_F32, 1, hcd),
    ]
}

fn write_synthetic_native_mtp_dir(mtp_dir: &Path, geom: &StrataGeometry) -> Result<(usize, usize)> {
    fs::create_dir_all(mtp_dir).map_err(Error::Io)?;
    let specs = synthetic_native_mtp_dense_specs(geom);

    let mut dense_txt = String::new();
    let mut dense_bin = Vec::new();
    for (idx, (name, dtype_str, ggml_type, rows, cols)) in specs.into_iter().enumerate() {
        let rb = strata_type_row_bytes(ggml_type, cols)?;
        let blen = rows * rb;
        let off = dense_bin.len();
        writeln!(dense_txt, "{name} {dtype_str} {rows} {cols} {off} {blen}")
            .map_err(|e| Error::Config(format!("dense.txt format error: {e}")))?;
        match ggml_type {
            STRATA_TYPE_F32 => {
                for _ in 0..(rows * cols) {
                    dense_bin.extend_from_slice(&1.0_f32.to_le_bytes());
                }
            }
            STRATA_TYPE_BF16 => {
                let bits = half::bf16::from_f32(0.05).to_bits().to_le_bytes();
                for _ in 0..(rows * cols) {
                    dense_bin.extend_from_slice(&bits);
                }
            }
            _ => {
                const Q8_0_BLOCK_BYTES: usize = 34;
                let mut block_row = vec![0u8; rb];
                let [s0, s1] = half::f16::from_f32(0.01).to_bits().to_le_bytes();
                let (blocks, _) = block_row.as_chunks_mut::<Q8_0_BLOCK_BYTES>();
                for block in blocks {
                    let [b0, b1, quants @ ..] = block;
                    *b0 = s0;
                    *b1 = s1;
                    for (j, slot) in quants.iter_mut().enumerate() {
                        *slot = match (idx + j) % 7 {
                            0 => 0,
                            1 => 1,
                            2 => 2,
                            3 => 3,
                            4 => 4,
                            5 => 5,
                            _ => 6,
                        };
                    }
                }
                for _ in 0..rows {
                    dense_bin.extend_from_slice(&block_row);
                }
            }
        }
    }
    fs::write(mtp_dir.join(STRATA_MTP_DENSE_TXT), dense_txt).map_err(Error::Io)?;
    fs::write(mtp_dir.join(STRATA_MTP_DENSE_BIN), dense_bin).map_err(Error::Io)?;
    write_synthetic_native_mtp_experts_and_vocab(mtp_dir, geom)
}

fn write_synthetic_native_mtp_experts_and_vocab(
    mtp_dir: &Path,
    geom: &StrataGeometry,
) -> Result<(usize, usize)> {
    let h = geom.n_embd;
    let sff = geom.n_ff_shared;
    let n_exp = geom.n_expert;
    let w_per_mat = sff * h;
    let crumbs_per_mat = w_per_mat.div_euclid(CRUMBS_PER_BYTE);
    let scales_per_mat = w_per_mat.div_euclid(MTP_EXPERT_GROUP_ELEMS) * BYTES_PER_F16;
    let expert_stride = 3 * (crumbs_per_mat + scales_per_mat);
    let mut experts_bin = vec![0u8; n_exp * expert_stride];
    let scale_f16 = half::f16::from_f32(0.025).to_bits().to_le_bytes();
    for eid in 0..n_exp {
        let base = eid * expert_stride;
        if let Some(crumb_slice) = experts_bin.get_mut(base..base + 3 * crumbs_per_mat) {
            crumb_slice.fill(0b01_10_01_00);
        }
        let s_start = base + 3 * crumbs_per_mat;
        if let Some(scale_slice) = experts_bin.get_mut(s_start..base + expert_stride) {
            let (pairs, _) = scale_slice.as_chunks_mut::<BYTES_PER_F16>();
            for pair in pairs {
                *pair = scale_f16;
            }
        }
    }
    fs::write(mtp_dir.join(STRATA_MTP_EXPERTS_BIN), experts_bin).map_err(Error::Io)?;

    // Two-tier `draft_vocab.bin`: Tier 1 = even IDs, Tier 2 = odd IDs.
    let vocab = u32::try_from(geom.n_vocab)
        .map_err(|err| Error::InvalidShape(format!("vocab overflows u32: {err}")))?;
    let mut dv_bytes = Vec::new();
    let mut tier1 = 0usize;
    let mut total = 0usize;
    for id in (0..vocab).step_by(2) {
        dv_bytes.extend_from_slice(&id.to_le_bytes());
        tier1 += 1;
        total += 1;
    }
    for id in (1..vocab).step_by(2) {
        dv_bytes.extend_from_slice(&id.to_le_bytes());
        total += 1;
    }
    fs::write(mtp_dir.join(STRATA_MTP_DRAFT_VOCAB_BIN), dv_bytes).map_err(Error::Io)?;
    Ok((tier1, total))
}

#[test]
fn l205_native_mtp_dir_synthetic_loader_and_head_only_shard_slicing() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    let full_dir = tmp.path().join("full");
    let head_dir = tmp.path().join("head_0_1");
    let worker_dir = tmp.path().join("worker_1_4");
    write_synthetic_strata_pack(
        &full_dir,
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_SPEC ^ 0xBEEF,
            nvfp4_ple: false,
        },
    )?;

    let model_probe =
        StrataModel::open(&full_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let (tier1, total) = write_synthetic_native_mtp_dir(
        &full_dir.join(STRATA_MTP_NATIVE_DIR),
        model_probe.geometry(),
    )?;

    // Head shard (`include_head_io = true`) MUST receive `mtp/`; worker MUST NOT!
    slice_local_strata_pack(
        &full_dir,
        &head_dir,
        &StrataShardSliceOptions::for_role(0..1, true, true),
    )?;
    slice_local_strata_pack(
        &full_dir,
        &worker_dir,
        &StrataShardSliceOptions::for_role(1..4, false, false),
    )?;
    assert!(
        head_dir
            .join(STRATA_MTP_NATIVE_DIR)
            .join(STRATA_MTP_DENSE_TXT)
            .is_file()
    );
    assert!(
        head_dir
            .join(STRATA_MTP_NATIVE_DIR)
            .join(STRATA_MTP_DENSE_BIN)
            .is_file()
    );
    assert!(
        head_dir
            .join(STRATA_MTP_NATIVE_DIR)
            .join(STRATA_MTP_EXPERTS_BIN)
            .is_file()
    );
    assert!(
        head_dir
            .join(STRATA_MTP_NATIVE_DIR)
            .join(STRATA_MTP_DRAFT_VOCAB_BIN)
            .is_file()
    );
    assert!(
        !worker_dir.join(STRATA_MTP_NATIVE_DIR).exists(),
        "worker shard must NEVER carry mtp/ directory"
    );

    // Load native MTP head directly from the sliced head shard and exercise commit + draft + rollback.
    let head_model =
        StrataModel::open(&head_dir, open_opts_cpu(StrataResidencyMode::ResidentFast))?;
    let mtp_head = StrataMtpHead::open_native_dir(
        &head_dir.join(STRATA_MTP_NATIVE_DIR),
        head_model.geometry(),
    )?;
    let tbl = mtp_head
        .draft_vocab_table()
        .ok_or_else(|| Error::Config("expected DraftVocabTable".to_owned()))?;
    assert_eq!(tbl.tier1_len(), tier1);
    assert_eq!(tbl.total_len(), total);
    assert!(tbl.contains_tier1(0));
    assert!(!tbl.contains_tier1(1));

    let mut mtp_st = StrataMtpState::new(&mtp_head, head_model.geometry(), TEST_CTX_LEN);
    let mut sess = head_model.new_session_state()?;
    let fake_residual = vec![0.25_f32; head_model.geometry().hc_dim()];
    mtp_head.commit_verified_step(
        &head_model,
        &mut sess.staging,
        4,
        &fake_residual,
        &mut mtp_st,
    )?;
    let drafts_before = mtp_head.draft_tokens(
        &head_model,
        &mut sess.staging,
        6,
        &fake_residual,
        3,
        &mut mtp_st,
    )?;
    assert_eq!(drafts_before.len(), 3);
    assert_eq!(mtp_st.last_projected_rows(), tier1);
    for &tok in &drafts_before {
        assert!(
            tbl.contains_tier1(tok),
            "Tier-1 draft token {tok} must be in Tier 1"
        );
    }

    // Commit another step, truncate back to pos 1, and verify identical drafts!
    mtp_head.commit_verified_step(
        &head_model,
        &mut sess.staging,
        8,
        &fake_residual,
        &mut mtp_st,
    )?;
    assert_eq!(mtp_st.committed_pos(), 2);
    mtp_st.truncate_to(1)?;
    assert_eq!(mtp_st.committed_pos(), 1);
    let drafts_after_rb = mtp_head.draft_tokens(
        &head_model,
        &mut sess.staging,
        6,
        &fake_residual,
        3,
        &mut mtp_st,
    )?;
    assert_eq!(drafts_before, drafts_after_rb);

    // Also verify `open_native_dir_with_options` exercises explicit fusion/crumb options cleanly.
    let alt_head = StrataMtpHead::open_native_dir_with_options(
        &head_dir.join(STRATA_MTP_NATIVE_DIR),
        head_model.geometry(),
        NativeMtpLoadOptions {
            fusion_mode: NativeMtpFusionMode::PerStreamGlobalRmsSum,
            crumb_law: NativeMtpCrumbLaw::Bitplane16Lsb,
        },
    )?;
    let mut alt_st = StrataMtpState::new(&alt_head, head_model.geometry(), TEST_CTX_LEN);
    let alt_drafts = alt_head.draft_tokens(
        &head_model,
        &mut sess.staging,
        6,
        &fake_residual,
        1,
        &mut alt_st,
    )?;
    assert_eq!(alt_drafts.len(), 1);

    // Verify DraftVocabTable validation rejects corrupt/out-of-range IDs loudly.
    assert!(DraftVocabTable::from_le_bytes(&[], 128).is_err());
    assert!(DraftVocabTable::from_le_bytes(&999_u32.to_le_bytes(), 128).is_err());
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn l205_uma_small_shared_expert_auto_skips_wgsl_compile_while_force_all_runs() -> Result<()> {
    if !gpu_compute::vulkan::context::device::is_loader_available() {
        return Ok(());
    }
    let Ok(ctx) = gpu_compute::vulkan::Context::builder()
        .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
        .build()
    else {
        return Ok(());
    };
    let dev: std::sync::Arc<dyn gpu_compute::device::ComputeDevice> = std::sync::Arc::new(ctx);

    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_SPEC ^ 0x7777,
            nvfp4_ple: false,
        },
    )?;

    let auto_uma = StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: pixel_fold_profile(),
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            requested_context_len: TEST_CTX_LEN,
            explicit_memory_budget_bytes: None,
            gpu_device: Some(std::sync::Arc::clone(&dev)),
            gpu_policy: StrataGpuPolicy::Auto,
        },
    )?;
    assert!(
        auto_uma.gpu().is_none(),
        "UMA Auto on small shared_expert (< 16 MiB) must skip WGSL shader compile completely"
    );

    let force_uma = StrataModel::open(
        tmp.path(),
        StrataModelOpenOptions {
            device_profile: pixel_fold_profile(),
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            requested_context_len: TEST_CTX_LEN,
            explicit_memory_budget_bytes: None,
            gpu_device: Some(dev),
            gpu_policy: StrataGpuPolicy::ForceAll,
        },
    )?;
    let force_gpu = force_uma
        .gpu()
        .ok_or_else(|| Error::Compute("ForceAll must still attach GPU".to_owned()))?;
    assert_eq!(
        force_gpu.uploaded_shared_expert_count(),
        force_uma.geometry().n_layers
    );
    Ok(())
}

#[test]
#[ignore = "requires FLM_TEST_REAL_WEIGHTS=1 and FLM_TEST_STRATA_PACK_DIR"]
fn l205_live_strata_pack_native_mtp_empirical_match_rate() -> Result<()> {
    let real_ok = std::env::var(ENV_REAL_WEIGHTS).is_ok_and(|v| v.trim() == "1");
    if !real_ok {
        return Err(Error::Config(format!(
            "set {ENV_REAL_WEIGHTS}=1 and {ENV_STRATA_PACK_DIR}=<pack_dir> to run ignored live MTP test"
        )));
    }
    let raw_pack = std::env::var(ENV_STRATA_PACK_DIR)
        .map_err(|err| Error::Config(format!("missing {ENV_STRATA_PACK_DIR}: {err}")))?;
    let model_dir = Path::new(raw_pack.trim());
    let mtp_dir = model_dir.join(STRATA_MTP_NATIVE_DIR);
    if !model_dir.join("model-skeleton.gguf").is_file()
        || !mtp_dir.join(STRATA_MTP_DENSE_TXT).is_file()
    {
        return Err(Error::Config(format!(
            "Strata pack with native mtp/ not found at '{}'",
            model_dir.display()
        )));
    }

    let model = StrataModel::open(
        model_dir,
        StrataModelOpenOptions {
            device_profile: flm_model::strata::session::probe_strata_device_profile(None),
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            requested_context_len: 512,
            explicit_memory_budget_bytes: None,
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )?;
    let prompt_tokens = model.tokenizer().encode(LIVE_MTP_PROMPT)?;
    let n_layers = model.geometry().n_layers;
    let hcd = model.geometry().hc_dim();
    let vocab = model.geometry().n_vocab;

    let mut trunk_state = model.new_session_state()?;
    let mut pf_pkt = model.begin_shard_batch(&mut trunk_state, &prompt_tokens, None)?;
    model.forward_layer_range_batch(&mut trunk_state, 0..n_layers, &mut pf_pkt, None)?;
    let mut logits = vec![0.0_f32; vocab];
    model.finish_shard_batch_lm_head(&mut trunk_state, &pf_pkt, &mut logits, None)?;

    let prompt_residuals = pf_pkt.residual_hc;
    let mut gen_tokens = Vec::with_capacity(LIVE_MTP_STEPS + 1);
    let mut gen_residuals = Vec::with_capacity(LIVE_MTP_STEPS);
    let first_tok = argmax_tie_lowest(&logits);
    gen_tokens.push(first_tok);

    let mut cur_tok = first_tok;
    for _step in 0..LIVE_MTP_STEPS {
        let mut step_pkt = model.begin_shard_step(&mut trunk_state, cur_tok, None)?;
        model.forward_layer_range_step(&mut trunk_state, 0..n_layers, &mut step_pkt, None)?;
        model.finish_shard_step_lm_head(&mut trunk_state, &step_pkt, &mut logits, None)?;
        gen_residuals.push(step_pkt.residual_hc);
        let next_tok = argmax_tie_lowest(&logits);
        gen_tokens.push(next_tok);
        cur_tok = next_tok;
    }

    let mut decoded_pieces = Vec::with_capacity(gen_tokens.len());
    for &t in &gen_tokens {
        decoded_pieces.push(model.tokenizer().decode(&[t], false)?);
    }
    eprintln!(
        "[L205] Strata trunk prompt_len={} greedy tokens={:?} pieces={:?}",
        prompt_tokens.len(),
        gen_tokens,
        decoded_pieces
    );

    assert!(
        model.has_mtp(),
        "StrataModel::open must auto-discover native mtp/ directory"
    );
    let auto_head = model
        .mtp_head()
        .ok_or_else(|| Error::Config("expected auto-discovered native StrataMtpHead".to_owned()))?;
    let mut mtp_st = StrataMtpState::new(&auto_head, model.geometry(), 512);
    for p_idx in 0..prompt_tokens.len().saturating_sub(1) {
        let r_prev = &prompt_residuals[p_idx * hcd..(p_idx + 1) * hcd];
        auto_head.commit_verified_step(
            &model,
            &mut trunk_state.staging,
            prompt_tokens[p_idx + 1],
            r_prev,
            &mut mtp_st,
        )?;
    }
    let mut prev_res: &[f32] =
        &prompt_residuals[(prompt_tokens.len() - 1) * hcd..prompt_tokens.len() * hcd];
    let mut default_matches = 0usize;
    let mut preds = Vec::with_capacity(LIVE_MTP_STEPS);
    for step in 0..LIVE_MTP_STEPS {
        let lead_tok = gen_tokens[step];
        let actual_next = gen_tokens[step + 1];
        let drafted = auto_head.draft_tokens(
            &model,
            &mut trunk_state.staging,
            lead_tok,
            prev_res,
            1,
            &mut mtp_st,
        )?;
        let pred = *drafted
            .first()
            .ok_or_else(|| Error::InvalidShape("expected 1 drafted token".to_owned()))?;
        preds.push(model.tokenizer().decode(&[pred], false)?);
        if pred == actual_next {
            default_matches += 1;
        }
        auto_head.commit_verified_step(
            &model,
            &mut trunk_state.staging,
            lead_tok,
            prev_res,
            &mut mtp_st,
        )?;
        prev_res = &gen_residuals[step];
    }
    eprintln!(
        "[L205] auto-discovered native MTP: {default_matches}/{LIVE_MTP_STEPS} exact top-1 matches | preds={preds:?}"
    );
    assert!(
        default_matches >= MIN_REQUIRED_MTP_TOP1_MATCHES,
        "Default native MTP matched only {default_matches}/{LIVE_MTP_STEPS} (< {MIN_REQUIRED_MTP_TOP1_MATCHES})"
    );
    Ok(())
}
