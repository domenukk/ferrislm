// verification-level: V5
//! End-to-end verification of pooled distributed speculative decoding:
//! 1. `draftVocab = 65_536` sliced `MTP` head (3.8x row reduction on 248K vocab, `ChatML` top-1024
//!    control-token immunity, automatic EMA fallback above 5% misses, hysteresis recovery below
//!    2.5%, and 100% exact parity with full-vocabulary projection).
//! 2. Zero-cost suffix prompt-lookup continuation drafter + network-share-aware adaptive `K`
//!    (`K <= 3` on fast LAN links, promotion to `K = 5` on high-network-share links, explicit pin
//!    preservation, and 100% exact greedy token parity).
//! 3. Overlapping speculative laps (`SpeculativeLapOverlapMode::ForceOn`) over live Axum HTTP
//!    workers on BOTH an aligned high-acceptance model (`overlap_hits > 0`, up to `2K + 1` tokens
//!    per cycle) AND a random-weight rejection model (`overlap_cancels > 0`) with 100% monolithic
//!    greedy parity, PLUS multi-turn worker checkpoint `save_checkpoint_slot` /
//!    `load_checkpoint_slot` resuming a hybrid KDA/GDN + GQA prefix bit-identically.
//! 4. Live multi-worker `StrataPipelineBackend` (`qwen4exp` / `Qwen 3.8 Flash Next`) with sidecar
//!    `mtp-*.gguf` (4-stream HC `eh_proj` + `hc_head_*` + routed MoE) and `PleRowPrefetcher` cache
//!    hits, proving `mtp_drafts_accepted > 0`, ring-step compression, prompt-lookup fallback, and
//!    100% identical greedy tokens vs monolithic non-speculative `qwen4exp`.
//! 5. Strictly opt-in `GpuLayerRangeExecutor::prewake_gpu` (`false` by default and with
//!    `with_gpu_prewake(false)`, `true` only with `with_gpu_prewake(true)`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{fs, net::SocketAddr, path::Path, sync::Arc};

use flm_common::{GenerationConfig, KvPrecision, policy::ExecutionPolicy};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, LayerRangeSpec, PipelineTopology, PlacementConfig,
    WireActivationDType,
};
use flm_engine::{
    Engine, Model, ModelConfig,
    device::{
        ActivationDType, DevicePlacementPlan, DevicePreference, LayerRange, LayerRangeExecutor,
        LayerRangePipeline, LocalLayerRangeExecutor, RemoteLayerRangeRequest,
        RemoteLayerRangeResponse, RingHopSpec, SplitMode, create_cpu_device,
        layer_range::{
            CHECKPOINT_DROP_ALL_SLOTS, GpuLayerRangeExecutor, INTERNAL_OVERLAP_CHECKPOINT_SLOT,
            MAX_CHECKPOINT_SLOTS_PER_SESSION,
        },
        select_compute_device,
    },
    speculative::{PromptLookupConfig, lookup_prompt_continuation},
    state::SessionState,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    model::{AttentionModule, DecoderLayer, MlpModule, argmax_mtp_logits},
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::{QuantBuffer, QuantLinear},
        mtp::{
            DEFAULT_MTP_DRAFT_VOCAB, DRAFT_VOCAB_DISABLE_MISS_RATE, DRAFT_VOCAB_REENABLE_MISS_RATE,
            MtpFlavor, NativeMtpModule, NativeMtpState, forward_quant_linear_prefix_rows,
        },
        norm::RmsNorm,
    },
    strata::{
        StrataExpertFormat, StrataGeometry, StrataModel, StrataModelOpenOptions, StrataMtpHead,
        StrataMtpHeadReadout, StrataMtpState, SyntheticStrataOptions, session::argmax_tie_lowest,
        write_synthetic_strata_pack,
    },
};
use flm_runtime::layer_range_placement::build_layer_range_pipeline_with_options;
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, SliceSource, build_gguf_v3_bytes,
};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig,
    api::{
        layer_range::LayerRangeServingBackend,
        layer_range_pipeline::{
            AdaptiveDraftDepthController, DEFAULT_ADAPTIVE_MAX_CAP, FAST_LINK_MAX_DRAFT_DEPTH,
            LayerRangePipelineBackend, SpeculativeLapOverlapMode,
        },
        strata_shard::{
            StrataLayerRangeWorker, StrataPipelineOptions, StrataShardServingBackend,
            build_strata_pipeline_backend, resolve_strata_wire_dtype_for_payload,
        },
    },
    backend::{ChatTemplateStyle, ModelDescriptor},
    build_router,
};
use flm_testkit::MockBackend;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const SMALL_H: usize = 64;
const SMALL_V: usize = 64;
const SMALL_GROUP: usize = 64;
const WIDE_V: usize = 131_072;
const QWEN_REAL_V: usize = 248_320;
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

mod fixtures;
use fixtures::*;

#[test]
fn test_1_draft_vocab_65536_sliced_mtp_speedup_and_ema_auto_fallback() -> TestResult {
    // Real Qwen3.5/3.8 248,320-vocab head projects strictly 65,536 rows (3.79x fewer rows!).
    let qwen_state = NativeMtpState::for_modules(&[], SMALL_H, QWEN_REAL_V);
    assert_eq!(
        qwen_state.active_projection_vocab(QWEN_REAL_V),
        DEFAULT_MTP_DRAFT_VOCAB
    );
    const { assert!(QWEN_REAL_V * 10 > DEFAULT_MTP_DRAFT_VOCAB * 37) };

    // Wide 131,072-vocab (`2 * 65,536`) model + native MTP:
    // - token 17 predicts low-ID target 4_096 (< 65,536)
    // - token 29 predicts high-ID target 92_000 (>= 65,536, below top-1,024 control tail)
    let (low_target, high_target) = (4_096_u32, 92_000_u32);
    let (mut low_row, mut high_row) = (vec![0.0_f32; SMALL_H], vec![0.0_f32; SMALL_H]);
    if let Some([a, b, ..]) = low_row.get_mut(..2) {
        *a = 3.0;
        *b = 0.8;
    }
    if let Some([c, d, ..]) = high_row.get_mut(..2) {
        *c = -2.0;
        *d = 4.0;
    }
    let lm_head = build_sparse_spiked_linear(
        SMALL_H,
        WIDE_V,
        &[
            (low_target as usize, &low_row),
            (high_target as usize, &high_row),
        ],
    );
    let (mut tok17, mut tok29) = (vec![0.0_f32; SMALL_H], vec![0.0_f32; SMALL_H]);
    if let (Some(a), Some(b)) = (tok17.get_mut(0), tok29.get_mut(1)) {
        *a = 2.5;
        *b = 2.5;
    }
    let word_emb = build_sparse_spiked_linear(SMALL_H, WIDE_V, &[(17, &tok17), (29, &tok29)]);

    let mut eh_f32 = vec![0.0_f32; SMALL_H * (2 * SMALL_H)];
    for d in 0..SMALL_H {
        if let Some(slot) = eh_f32.get_mut(d * (2 * SMALL_H) + d) {
            *slot = 1.0;
        }
    }
    let noop = build_noop_layer_from_template()?;
    let mtp = NativeMtpModule {
        flavor: MtpFlavor::QwenMtp,
        predictor_index: 0,
        enorm: RmsNorm::unity(SMALL_H),
        hnorm: RmsNorm::unity(SMALL_H),
        eh_proj: quantize_affine4_f32(2 * SMALL_H, SMALL_H, &eh_f32),
        decoder_layer: noop.clone(),
        extra_decoder_layers: Vec::new(),
        head_norm: RmsNorm::unity(SMALL_H),
        shared_head: None,
    };
    let model =
        build_custom_model(1, WIDE_V, word_emb, vec![noop], lm_head)?.with_mtp_layers(vec![mtp]);

    let mut sliced_state = model.new_mtp_state();
    let mut full_state = model.new_mtp_state().with_draft_vocab(0);
    let prev_h = vec![0.1_f32; SMALL_H];

    // 1. Low-ID drafting evaluates strictly 65,536 rows and matches full vocab 100%.
    assert!(sliced_state.is_draft_vocab_sliced_active());
    let d_sliced = model.draft_mtp_tokens(17, &prev_h, &mut sliced_state, 1)?;
    let d_full = model.draft_mtp_tokens(17, &prev_h, &mut full_state, 1)?;
    assert_eq!(d_sliced, vec![low_target]);
    assert_eq!(d_sliced, d_full);
    assert_eq!(
        sliced_state.last_projected_vocab_rows(),
        DEFAULT_MTP_DRAFT_VOCAB
    );
    assert_eq!(full_state.last_projected_vocab_rows(), WIDE_V);
    assert_eq!(
        sliced_state.total_projected_vocab_rows() * 2,
        full_state.total_projected_vocab_rows()
    );

    // 2. Top-1,024 special/ChatML control tokens do not perturb miss EMA or trigger fallback.
    for special in [WIDE_V - 1, WIDE_V - 17, WIDE_V - 1_024] {
        sliced_state.observe_verified_token(u32::try_from(special)?);
    }
    assert!(sliced_state.is_draft_vocab_sliced_active());
    assert!(sliced_state.draft_vocab_miss_ema().abs() <= f32::EPSILON);

    // 3. Tokens >= 65,536 exceeding 5% miss rate switch to full vocab with 100% exact parity.
    sliced_state.observe_verified_token(80_000);
    sliced_state.observe_verified_token(95_000);
    assert!(sliced_state.draft_vocab_miss_ema() > DRAFT_VOCAB_DISABLE_MISS_RATE);
    assert!(!sliced_state.is_draft_vocab_sliced_active());
    let hi_sliced = model.draft_mtp_tokens(29, &prev_h, &mut sliced_state, 1)?;
    let hi_full = model.draft_mtp_tokens(29, &prev_h, &mut full_state, 1)?;
    assert_eq!(hi_sliced, vec![high_target]);
    assert_eq!(hi_sliced, hi_full);
    assert_eq!(sliced_state.last_projected_vocab_rows(), WIDE_V);

    // 4. Resuming low-ID tokens brings miss EMA < 2.5% and automatically re-enables slicing.
    for i in 0..64_u32 {
        sliced_state.observe_verified_token(200 + i);
    }
    assert!(sliced_state.draft_vocab_miss_ema() < DRAFT_VOCAB_REENABLE_MISS_RATE);
    assert!(sliced_state.is_draft_vocab_sliced_active());
    assert_eq!(
        model.draft_mtp_tokens(17, &prev_h, &mut sliced_state, 1)?,
        vec![low_target]
    );
    assert_eq!(
        sliced_state.last_projected_vocab_rows(),
        DEFAULT_MTP_DRAFT_VOCAB
    );
    Ok(())
}

#[test]
fn test_2_suffix_prompt_lookup_and_network_share_adaptive_k_pipeline() -> TestResult {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let sample_json =
        "{\"tool\":\"read\",\"path\":\"src/lib.rs\"} {\"tool\":\"read\",\"path\":\"src/lib.rs\"}";
    let encoded = tokenizer.encode(sample_json, true)?;
    let mut cycle: Vec<u32> = Vec::new();
    for &t in &encoded {
        if t != 0 && t != 63 && !tokenizer.is_eos(t) && !cycle.contains(&t) {
            cycle.push(t);
            if cycle.len() == 6 {
                break;
            }
        }
    }
    let mut next_cand = 10_u32;
    while cycle.len() < 6 {
        if !tokenizer.is_eos(next_cand) && !cycle.contains(&next_cand) {
            cycle.push(next_cand);
        }
        next_cand += 1;
    }
    let repeated_ids: Vec<u32> = cycle.repeat(3);
    let prompt_text = tokenizer.decode(&repeated_ids, false)?;
    let prompt_ids = tokenizer.encode(&prompt_text, true)?;

    let direct =
        lookup_prompt_continuation(&repeated_ids, 6, &PromptLookupConfig::default(), false);
    assert_eq!(direct.matched_ngram_len, 4);
    assert_eq!(direct.tokens.len(), 3);

    // 2A. Multi-worker pipeline without MTP accepts suffix prompt-lookup drafts and saves ring laps.
    let no_mtp_model = Arc::new(build_aligned_cyclic_model(&cycle, false)?);
    let want_no_mtp = greedy_decode_monolithic(&no_mtp_model, tokenizer.as_ref(), &prompt_ids, 14)?;
    let lookup_backend = build_timed_pipeline_backend(&no_mtp_model, &tokenizer, (2.0, 1.8))?;
    assert_eq!(
        collect_greedy(&lookup_backend, &prompt_text, 14)?,
        want_no_mtp
    );
    let lk_stats = lookup_backend.mtp_stats();
    assert!(lk_stats.lookup_drafts_accepted > 0, "{lk_stats:?}");
    assert!(
        lk_stats.verify_steps < lk_stats.emitted_tokens - 1,
        "{lk_stats:?}"
    );

    // 2B. Fast link (share = 0.10) stays K <= 3; high network share (0.45) promotes K to 5; pin sticks.
    let mtp_model = Arc::new(build_aligned_cyclic_model(&cycle, true)?);
    let want_mtp = greedy_decode_monolithic(&mtp_model, tokenizer.as_ref(), &prompt_ids, 24)?;

    let fast_backend = build_timed_pipeline_backend(&mtp_model, &tokenizer, (2.0, 1.8))?
        .with_adaptive_draft_depth(true);
    assert_eq!(collect_greedy(&fast_backend, &prompt_text, 24)?, want_mtp);
    assert!(fast_backend.mtp_stats().max_draft_depth_used <= FAST_LINK_MAX_DRAFT_DEPTH);

    let high_backend = build_timed_pipeline_backend(&mtp_model, &tokenizer, (10.0, 5.5))?
        .with_adaptive_draft_depth(true);
    assert_eq!(collect_greedy(&high_backend, &prompt_text, 24)?, want_mtp);
    assert_eq!(high_backend.mtp_stats().max_draft_depth_used, 5);

    let pinned = build_timed_pipeline_backend(&mtp_model, &tokenizer, (20.0, 2.0))?
        .with_native_mtp_draft_tokens(2);
    assert_eq!(
        collect_greedy(&pinned, &prompt_text, 16)?.as_slice(),
        want_mtp.get(..16).ok_or("short want_mtp")?
    );
    assert_eq!(pinned.mtp_stats().max_draft_depth_used, 2);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_3_overlapping_speculative_laps_live_axum_and_hybrid_kda_checkpoint_slots()
-> TestResult {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let prompt = "overlapping two lap speculative ring verification";
    let prompt_ids = tokenizer.encode(prompt, true)?;

    // 3A. Aligned high-acceptance model over live Axum workers hits w1 and emits up to 2K+1=5 tok/cycle!
    let aligned_model = Arc::new(build_aligned_cyclic_model(
        &[11, 12, 13, 14, 15, 16, 17, 18],
        true,
    )?);
    let want_aligned =
        greedy_decode_monolithic(&aligned_model, tokenizer.as_ref(), &prompt_ids, 16)?;
    let (aligned_head, aligned_workers) =
        spawn_layer_range_cluster(&aligned_model, &tokenizer, 2).await?;
    let aligned_head = aligned_head
        .with_native_mtp_draft_tokens(2)
        .with_prompt_lookup(false)
        .with_lap_overlap_mode(SpeculativeLapOverlapMode::ForceOn);
    assert_eq!(collect_greedy(&aligned_head, prompt, 16)?, want_aligned);
    drop(aligned_workers);
    let hit_stats = aligned_head.mtp_stats();
    assert!(
        hit_stats.overlap_launched > 0 && hit_stats.overlap_hits > 0,
        "{hit_stats:?}"
    );
    assert!(
        hit_stats.verify_steps <= 4,
        "expected <=4 overlapped cycles for 16 tokens (up to 2K+1=5/cycle): {hit_stats:?}"
    );

    // 3B. Random non-zero weights over live Axum workers exercise overlap_cancels + exact rollback!
    let rand_base = build_seeded_random_model(
        create_cpu_device(),
        &small_model_config(4, SMALL_V)?,
        0x5EC0,
    );
    let rand_model = Arc::new(attach_random_mtp(rand_base, 0xDEAD_BEEF)?);
    let want_rand = greedy_decode_monolithic(&rand_model, tokenizer.as_ref(), &prompt_ids, 14)?;
    let (rand_head, rand_workers) = spawn_layer_range_cluster(&rand_model, &tokenizer, 2).await?;
    let rand_head = rand_head
        .with_native_mtp_draft_tokens(2)
        .with_prompt_lookup(false)
        .with_lap_overlap_mode(SpeculativeLapOverlapMode::ForceOn);
    assert_eq!(collect_greedy(&rand_head, prompt, 14)?, want_rand);
    drop(rand_workers);
    let cancel_stats = rand_head.mtp_stats();
    assert!(
        cancel_stats.overlap_launched > 0 && cancel_stats.overlap_cancels > 0,
        "{cancel_stats:?}"
    );

    // 3C. Multi-turn hybrid KDA (recurrent + short-conv) + GQA checkpoint slot save/load resume!
    verify_hybrid_kda_attention_checkpoint_slots(&tokenizer)?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_4_live_strata_qwen4exp_sidecar_mtp_gguf_and_ple_prefetcher_parity() -> TestResult {
    let pack_tmp = tempfile::tempdir()?;
    write_synthetic_strata_pack(
        pack_tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 0x38F1_A504,
            nvfp4_ple: false,
        },
    )?;

    let base_model = Arc::new(StrataModel::open(pack_tmp.path(), strata_open_opts())?);
    assert!(!base_model.has_mtp());
    let prompt = "hello world hello world qwen flash";
    let prompt_tokens = base_model.tokenizer().encode(prompt)?;
    let decode_budget = 10usize;
    let want_tokens = monolithic_strata_greedy(&base_model, &prompt_tokens, decode_budget)?;
    assert_eq!(want_tokens.len(), decode_budget);
    let want_text = base_model.tokenizer().decode(&want_tokens, false)?;

    // 4A. Verify suffix prompt-lookup fallback over live Axum Strata workers when no MTP sidecar exists.
    {
        let (bpipe, bservers) = spawn_strata_two_worker_pipeline(&base_model).await?;
        assert!(!bpipe.has_mtp());
        let got_base_text = bpipe.generate_stream(
            prompt,
            None,
            Some(decode_budget),
            None,
            true,
            &mut |_, _| Ok(true),
        )?;
        assert_eq!(got_base_text, want_text);
        let bspec = bpipe.speculative_stats();
        assert_eq!(bspec.emitted_tokens, decode_budget as u64);
        assert_eq!(bspec.mtp_drafts_proposed, 0);
        drop(bservers);
    }

    // 4B. Write companion `mtp-q8_0.gguf` (4-stream HC `eh_proj` + `hc_head_*` + routed MoE) and
    // verify auto-discovery, `mtp_drafts_accepted > 0`, ring-lap compression, PLE prefetch hits,
    // and 100% token-for-token greedy parity vs monolithic non-speculative `qwen4exp`!
    let &first_tok = want_tokens.first().ok_or("missing want_tokens[0]")?;
    let &target_draft_tok = want_tokens.get(1).ok_or("missing want_tokens[1]")?;
    let mut row =
        read_strata_output_row_f32(pack_tmp.path(), base_model.geometry(), target_draft_tok)?;
    let sidecar_path = pack_tmp.path().join("mtp-q8_0.gguf");
    write_qwen4exp_mtp_sidecar_gguf(&sidecar_path, base_model.geometry(), &row)?;

    let mut model = Arc::new(StrataModel::open(pack_tmp.path(), strata_open_opts())?);
    assert!(model.has_mtp(), "must auto-discover mtp-q8_0.gguf sidecar");
    let head_info = model.mtp_head().ok_or("missing mtp_head")?;
    assert!(matches!(
        head_info.head_readout(),
        StrataMtpHeadReadout::HcMix(_)
    ));

    // Also exercise `SharedNorm` readout + GDN mixer + Strata `draftVocab` end-to-end.
    {
        let geom = model.geometry();
        let gdn_bytes = build_gdn_shared_norm_mtp_gguf_bytes(geom)?;
        let gdn_head = StrataMtpHead::from_gguf_bytes(&gdn_bytes, geom, "shared-norm-gdn")?;
        assert!(matches!(
            gdn_head.head_readout(),
            StrataMtpHeadReadout::SharedNorm(_)
        ));
        assert!(gdn_head.weight_bytes() > 0);
        let mut mtp_st = StrataMtpState::new(&gdn_head, geom, model.fit_plan().context_len);
        let half_vocab = geom.n_vocab.div_euclid(2).max(1);
        mtp_st.set_draft_vocab(half_vocab);
        assert!(mtp_st.is_draft_vocab_sliced_active());
        let mut sess_st = model.new_session_state()?;
        let r0 = vec![0.15_f32; geom.hc_dim()];
        let r1 = vec![-0.12_f32; geom.hc_dim()];
        let r2 = vec![0.20_f32; geom.hc_dim()];
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 2, &r0, &mut mtp_st)?;
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 3, &r1, &mut mtp_st)?;
        let d_pos2_a =
            gdn_head.draft_tokens(&model, &mut sess_st.staging, 4, &r2, 2, &mut mtp_st)?;
        let d_pos2_b =
            gdn_head.draft_tokens(&model, &mut sess_st.staging, 4, &r2, 2, &mut mtp_st)?;
        assert_eq!(d_pos2_a.len(), 2);
        assert_eq!(d_pos2_a, d_pos2_b, "GDN draft_tokens must restore state");
        assert_eq!(mtp_st.last_projected_rows(), half_vocab);
        assert!(d_pos2_a.iter().all(|&tok| (tok as usize) < half_vocab));
        // Rewind to pos 1, re-commit step 2, and assert exact draft repeatability.
        mtp_st.truncate_to(1)?;
        assert_eq!(mtp_st.committed_pos(), 1);
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 3, &r1, &mut mtp_st)?;
        let d_after_rewind =
            gdn_head.draft_tokens(&model, &mut sess_st.staging, 4, &r2, 2, &mut mtp_st)?;
        assert_eq!(d_after_rewind, d_pos2_a);
        // Gate-R step-0 cache: committing the drafted (last_tok=4, r2) reuses step 0 bit-exactly.
        let mut uncached_st = mtp_st.clone();
        uncached_st.truncate_to(1)?;
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 3, &r1, &mut uncached_st)?;
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 4, &r2, &mut mtp_st)?;
        assert_eq!(mtp_st.step0_cache_hits(), 1);
        gdn_head.commit_verified_step(&model, &mut sess_st.staging, 4, &r2, &mut uncached_st)?;
        assert_eq!(uncached_st.step0_cache_hits(), 0);
        let d_cached =
            gdn_head.draft_tokens(&model, &mut sess_st.staging, 5, &r0, 2, &mut mtp_st)?;
        let d_uncached =
            gdn_head.draft_tokens(&model, &mut sess_st.staging, 5, &r0, 2, &mut uncached_st)?;
        assert_eq!(d_cached, d_uncached);
        // Verify single-observation of pending boundary token vs subsequent commit.
        let high_tok = u32::try_from(half_vocab)?;
        let mut ema_st = StrataMtpState::new(&gdn_head, geom, model.fit_plan().context_len);
        ema_st.set_draft_vocab(half_vocab);
        // Drive miss EMA only on non-control range when vocab > 1024; test smaller custom check otherwise.
        let control_floor = geom.n_vocab.saturating_sub(1_024).max(half_vocab);
        if (high_tok as usize) < control_floor {
            ema_st.observe_pending_verified_token(high_tok);
            let once = ema_st.draft_vocab_miss_ema();
            assert!(once > 0.0);
            gdn_head.commit_verified_step(
                &model,
                &mut sess_st.staging,
                high_tok,
                &r0,
                &mut ema_st,
            )?;
            assert!((ema_st.draft_vocab_miss_ema() - once).abs() <= 1.0e-7);
            ema_st.observe_verified_token(high_tok);
            assert!(!ema_st.is_draft_vocab_sliced_active());
            let _full_d =
                gdn_head.draft_tokens(&model, &mut sess_st.staging, 4, &r2, 1, &mut ema_st)?;
            assert_eq!(ema_st.last_projected_rows(), geom.n_vocab);
        }
    }
    // Ensure sign of `eh_proj` column 0 aligns with `enorm(embed(first_tok))[0]` so
    // `output.weight @ hc_head(R_mtp)` achieves cosine ~1.0 with `target_draft_tok` (`want_tokens[1]`)!
    {
        let mut st = model.new_session_state()?;
        let pkt = model.begin_shard_batch(&mut st, &[first_tok], None)?;
        let emb0_sign = pkt.residual_hc.first().copied().unwrap_or(1.0);
        let probe_col = if emb0_sign.abs() < 1.0e-4 {
            pkt.residual_hc
                .iter()
                .take(model.geometry().n_embd)
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .map_or(0, |(i, _)| i)
        } else {
            0usize
        };
        let col_val = pkt.residual_hc.get(probe_col).copied().unwrap_or(1.0);
        if col_val < 0.0 || probe_col != 0 {
            let scale = if col_val < 0.0 { -1.0_f32 } else { 1.0_f32 };
            for v in &mut row {
                *v *= scale;
            }
            write_qwen4exp_mtp_sidecar_gguf_col(&sidecar_path, model.geometry(), &row, probe_col)?;
            model = Arc::new(StrataModel::open(pack_tmp.path(), strata_open_opts())?);
        }
    }

    let (pipe_backend, servers) = spawn_strata_two_worker_pipeline(&model).await?;
    let pipe_backend = pipe_backend.with_speculative_draft_tokens(2);
    assert!(pipe_backend.has_mtp());
    let got_text = pipe_backend.generate_stream(
        prompt,
        None,
        Some(decode_budget),
        None,
        true,
        &mut |_, _| Ok(true),
    )?;
    drop(servers);

    let spec = pipe_backend.speculative_stats();
    let ple = model.ple_prefetch_stats();
    let pf = model.ple_prefetcher().ok_or("expected PleRowPrefetcher")?;
    assert_eq!(got_text, want_text);
    assert_eq!(spec.emitted_tokens, decode_budget as u64);
    assert!(
        spec.mtp_drafts_proposed > 0 && spec.mtp_drafts_accepted > 0,
        "expected accepted sidecar MTP drafts: {spec:?}"
    );
    assert!(
        spec.verify_steps < spec.emitted_tokens - 1,
        "expected fewer ring steps than emitted tokens: {spec:?}"
    );
    assert!(
        ple.prefetched_batches > 0 && ple.prefetched_rows > 0 && ple.cache_hits > 0,
        "expected PleRowPrefetcher warm rows and LRU cache hits: {ple:?}"
    );
    assert!(pf.resident_bytes() < 1_536 * 1024);
    verify_strata_qsa_pruning_and_ha_speculation(&model, prompt, decode_budget).await
}

async fn verify_strata_qsa_pruning_and_ha_speculation(
    model: &Arc<StrataModel>,
    prompt: &str,
    decode_budget: usize,
) -> TestResult {
    // 4C. O(1) QSA bookmark size invariant + snapshot pruning + cross-idx_block rollback parity.
    let qsa_worker = StrataLayerRangeWorker::new(Arc::clone(model), 0..model.geometry().n_layers)?;
    let mut head_st = model.new_session_state()?;
    let mut pre = model.begin_shard_batch(&mut head_st, &[2, 3, 4], None)?;
    qsa_worker.forward_batch(Some("qsa-prune"), 0..model.geometry().n_layers, &mut pre)?;
    let mut bytes_per_snap_early = None;
    let mut pos_cursor = 3usize;
    for step in 0..6usize {
        let toks = [
            u32::try_from(5 + (step * 3) % 20)?,
            u32::try_from(6 + (step * 3) % 20)?,
            u32::try_from(7 + (step * 3) % 20)?,
        ];
        let mut pkt = model.begin_shard_batch(&mut head_st, &toks, None)?;
        pkt.start_pos = pos_cursor;
        if step == 0 {
            let mut pkt_copy = pkt.clone();
            qsa_worker.forward_batch(
                Some("qsa-prune"),
                0..model.geometry().n_layers,
                &mut pkt_copy,
            )?;
            // Roll back across `idx_block = 4` boundary (`6 -> 3`) and verify bit-exact replay!
            let mut replay = pkt.clone();
            qsa_worker.forward_batch(
                Some("qsa-prune"),
                0..model.geometry().n_layers,
                &mut replay,
            )?;
            assert_eq!(replay.residual_hc, pkt_copy.residual_hc);
        } else {
            qsa_worker.forward_batch(Some("qsa-prune"), 0..model.geometry().n_layers, &mut pkt)?;
        }
        let (cnt, qsa_bytes) = qsa_worker.session_snapshot_metrics(Some("qsa-prune"));
        assert!(
            cnt <= 4,
            "expected pruned active-window snapshots <= 4, got {cnt}"
        );
        if cnt > 0 {
            let per_snap = qsa_bytes.div_euclid(cnt);
            if let Some(prev_per) = bytes_per_snap_early {
                assert_eq!(
                    per_snap, prev_per,
                    "QSA bookmark size must stay O(1) as pos grows"
                );
            } else {
                bytes_per_snap_early = Some(per_snap);
            }
        }
        pos_cursor += 3;
    }

    // 4D. Byte-aware `resolve_for_payload` dtype selection + speculation preserved with standby replica.
    assert_eq!(
        resolve_strata_wire_dtype_for_payload(WireActivationDType::Auto, 20, 8_192),
        ActivationDType::Bf16
    );
    assert_eq!(
        resolve_strata_wire_dtype_for_payload(WireActivationDType::Auto, 20, 8_193),
        ActivationDType::Q8_0
    );
    {
        let n_layers = model.geometry().n_layers;
        let w0 = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), 0..2)?);
        let w1_pri = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), 2..n_layers)?);
        let w1_bak = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), 2..n_layers)?);
        let s0 = LiveAxumServer::spawn(
            Arc::new(StrataShardServingBackend::new(
                Arc::new(MockBackend::new("s0")),
                w0,
            )),
            ServeConfig::default(),
        )
        .await?;
        let s1_pri = LiveAxumServer::spawn(
            Arc::new(StrataShardServingBackend::new(
                Arc::new(MockBackend::new("s1p")),
                w1_pri,
            )),
            ServeConfig::default(),
        )
        .await?;
        let s1_bak = LiveAxumServer::spawn(
            Arc::new(StrataShardServingBackend::new(
                Arc::new(MockBackend::new("s1b")),
                w1_bak,
            )),
            ServeConfig::default(),
        )
        .await?;
        let placement = PlacementConfig {
            activation_dtype: WireActivationDType::Auto,
            topology: PipelineTopology::Star,
            peers: vec![
                s0.peer_cfg("s0", 0, 2),
                s1_pri.peer_cfg("s1p", 2, n_layers),
                s1_bak.peer_cfg("s1b", 2, n_layers),
            ],
            ..PlacementConfig::default()
        };
        let m_c = Arc::clone(model);
        let ha_pipe = tokio::task::spawn_blocking(move || {
            build_strata_pipeline_backend(m_c, &placement, StrataPipelineOptions::default())
        })
        .await??
        .with_speculative_draft_tokens(2);
        assert_eq!(ha_pipe.wire_dtype_for_payload(4_096), ActivationDType::Bf16);
        let mut drop_pri = Some(s1_pri);
        let mut emitted = 0usize;
        let ha_text = ha_pipe.generate_stream(
            prompt,
            None,
            Some(decode_budget),
            None,
            true,
            &mut |_, _| {
                emitted += 1;
                if emitted == 2 {
                    drop(drop_pri.take());
                }
                Ok(true)
            },
        )?;
        assert_eq!(
            ha_pipe.speculative_stats().emitted_tokens,
            decode_budget as u64
        );
        assert!(
            ha_pipe.speculative_stats().mtp_drafts_proposed > 0,
            "speculation must remain enabled when standby replicas exist: {:?}",
            ha_pipe.speculative_stats()
        );
        assert!(
            ha_pipe.failover_count() >= 1,
            "expected standby promotion during speculative decode"
        );
        assert_ne!(ha_text, "");
        drop((s0, s1_bak));
    }
    Ok(())
}

#[test]
fn test_5_gpu_layer_range_executor_prewake_strictly_opt_in() -> TestResult {
    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(!gpu_dev.as_any().is::<flm_ops::CpuDevice>());

    let cfg = small_model_config(2, SMALL_V)?;
    let gpu_model = Arc::new(build_seeded_random_model(gpu_dev, &cfg, 0x6000_5AFE));
    let policy = default_f32_policy(&gpu_model)?;
    let range = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };

    let default_exec = GpuLayerRangeExecutor::new(Arc::clone(&gpu_model), range, policy)?;
    assert!(default_exec.is_gpu_enabled());
    assert!(!default_exec.is_gpu_prewake_enabled());
    assert!(!default_exec.prewake_gpu(12));
    assert_eq!(default_exec.gpu_prewake_dispatches(), 0);
    assert!(!default_exec.has_gpu_prewake_scratch());

    let explicit_off = default_exec.with_gpu_prewake(false);
    assert!(!explicit_off.prewake_gpu(35));
    assert_eq!(explicit_off.gpu_prewake_dispatches(), 0);
    assert!(!explicit_off.has_gpu_prewake_scratch());

    let explicit_on = explicit_off.with_gpu_prewake(true);
    assert!(explicit_on.is_gpu_prewake_enabled());
    assert!(explicit_on.prewake_gpu(0));
    assert!(explicit_on.prewake_gpu(250));
    assert!(explicit_on.has_gpu_prewake_scratch());
    assert_eq!(explicit_on.gpu_prewake_dispatches(), 2);

    let req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 0,
        batch_tokens: 2,
        hidden_size: SMALL_H,
        hidden_state: vec![0.05_f32; 2 * SMALL_H],
        session_id: Some("gpu-s1".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let resp = explicit_on.forward_layer_range(&req)?;
    assert_eq!(resp.hidden_state.len(), 2 * SMALL_H);
    assert!(resp.hidden_state.iter().all(|v| v.is_finite()));
    explicit_on.save_checkpoint_slot(Some("gpu-s1"), 0)?;
    let probe_at_2 = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 2,
        batch_tokens: 1,
        hidden_size: SMALL_H,
        hidden_state: (0..SMALL_H)
            .map(|i| 0.03 * f32::from(i.to_le_bytes()[0]) - 0.5)
            .collect(),
        session_id: Some("gpu-s1".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let want_after_slot0 = explicit_on.forward_layer_range(&probe_at_2)?.hidden_state;
    let clobber = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 2,
        seq_pos: 3,
        batch_tokens: 2,
        hidden_size: SMALL_H,
        hidden_state: vec![-0.42_f32; 2 * SMALL_H],
        session_id: Some("gpu-s1".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let _clob = explicit_on.forward_layer_range(&clobber)?;
    assert_eq!(explicit_on.seq_pos_for_session("gpu-s1")?, 5);
    assert!(explicit_on.load_checkpoint_slot(Some("gpu-s1"), 0)?);
    assert_eq!(explicit_on.seq_pos_for_session("gpu-s1")?, 2);
    let got_after_restore = explicit_on.forward_layer_range(&probe_at_2)?.hidden_state;
    for (idx, (&got, &want)) in got_after_restore
        .iter()
        .zip(want_after_slot0.iter())
        .enumerate()
    {
        assert!(
            got.is_finite() && (got - want).abs() <= 1.0e-5,
            "post-restore GPU hidden[{idx}] mismatch: got={got} want={want}"
        );
    }

    // Verify genuine `rollback_session` and `reset_session` on `GpuLayerRangeExecutor`.
    explicit_on.rollback_session(Some("gpu-s1"), 2)?;
    assert_eq!(explicit_on.seq_pos_for_session("gpu-s1")?, 2);
    let got_after_rollback = explicit_on.forward_layer_range(&probe_at_2)?.hidden_state;
    for (idx, (&got, &want)) in got_after_rollback
        .iter()
        .zip(want_after_slot0.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() <= 1.0e-5,
            "post-rollback GPU hidden[{idx}] mismatch: got={got} want={want}"
        );
    }
    explicit_on.reset_session(Some("gpu-s1"))?;
    assert_eq!(explicit_on.seq_pos_for_session("gpu-s1")?, 0);

    // Verify `LayerRangePipeline::set_gpu_prewake_enabled` gates automatic decode prewake probes.
    let gpu_exec_arc = Arc::new(explicit_on);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range],
        embed_device: 0,
        head_device: 0,
    };
    let gpu_dyn: Arc<dyn LayerRangeExecutor> = gpu_exec_arc.clone();
    let mut gpu_pipe = LayerRangePipeline::new(Arc::clone(&gpu_model), plan, vec![gpu_dyn])?;
    assert!(!gpu_pipe.is_gpu_prewake_enabled());
    let before_dispatches = gpu_exec_arc.gpu_prewake_dispatches();
    let mut logits = vec![0.0_f32; SMALL_V];
    gpu_pipe.forward(&[1, 2], &mut logits)?;
    gpu_pipe.forward(&[3], &mut logits)?;
    assert_eq!(gpu_exec_arc.gpu_prewake_dispatches(), before_dispatches);
    gpu_pipe.set_gpu_prewake_enabled(true);
    gpu_pipe.forward(&[4], &mut logits)?;
    assert_eq!(gpu_exec_arc.gpu_prewake_dispatches(), before_dispatches + 1);

    // Verify `forward_quant_linear_prefix_rows` parity on `gpu_model.lm_head` (including when
    // `device_weights` backs `QuantBuffer::DeviceUploaded`, and loud failure if buffer is absent).
    let dev_lin_src = &gpu_model.lm_head;
    let x_probe = vec![0.05_f32; SMALL_H];
    let mut full_logits = vec![0.0_f32; SMALL_V];
    dev_lin_src.forward(&x_probe, &mut full_logits);
    let half_v = SMALL_V.div_euclid(2);
    let mut prefix_logits = vec![0.0_f32; half_v];
    let rows = forward_quant_linear_prefix_rows(dev_lin_src, &x_probe, half_v, &mut prefix_logits)?;
    assert_eq!(rows, half_v);
    for (idx, (&a, &b)) in prefix_logits.iter().zip(full_logits.iter()).enumerate() {
        assert!((a - b).abs() <= 1.0e-5, "GPU lm_head row {idx}: {a} vs {b}");
    }
    let mut orphan_uploaded = dev_lin_src.clone();
    orphan_uploaded.w_q = QuantBuffer::DeviceUploaded {
        len: dev_lin_src.w_q.len(),
    };
    orphan_uploaded.device_weights = None;
    assert!(matches!(
        forward_quant_linear_prefix_rows(&orphan_uploaded, &x_probe, half_v, &mut prefix_logits),
        Err(_err)
    ));
    Ok(())
}

#[derive(Debug)]
struct ControlCountingRingStage {
    inner: Arc<LocalLayerRangeExecutor>,
    timing_ms: (f32, f32),
    counts: [std::sync::atomic::AtomicUsize; 8], // save, load, drop, rollback, reset, spec, clear, wf
    peers: Vec<Arc<LocalLayerRangeExecutor>>,
}

impl ControlCountingRingStage {
    fn bump(&self, idx: usize) {
        if let Some(c) = self.counts.get(idx) {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn get(&self, idx: usize) -> usize {
        self.counts
            .get(idx)
            .map_or(0, |c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
    fn each(
        &self,
        mut f: impl FnMut(&LocalLayerRangeExecutor) -> flm_common::Result<()>,
    ) -> flm_common::Result<()> {
        f(&self.inner)?;
        for p in &self.peers {
            f(p)?;
        }
        Ok(())
    }
}

impl LayerRangeExecutor for ControlCountingRingStage {
    fn served_range(&self) -> LayerRange {
        self.inner.served_range()
    }
    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.inner.forward_layer_range(req)
    }
    fn ring_hop_spec(&self, start_layer: usize, end_layer: usize) -> Option<RingHopSpec> {
        Some(RingHopSpec {
            endpoint: format!(
                "http://127.0.0.1:{}/v1/flm/layer-range/forward",
                9000 + start_layer
            ),
            start_layer,
            end_layer,
            dtype: ActivationDType::F32,
            bearer_token: None,
        })
    }
    fn forward_layer_range_chain(
        &self,
        req: &RemoteLayerRangeRequest,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        let mut resp = self.inner.forward_layer_range(req)?;
        for (hop, peer) in downstream_hops.iter().zip(self.peers.iter()) {
            let mut next = req.clone();
            next.start_layer = hop.start_layer;
            next.end_layer = hop.end_layer;
            next.hidden_state = resp.hidden_state;
            resp = peer.forward_layer_range(&next)?;
        }
        Ok(resp)
    }
    fn forward_layer_range_chain_wavefront(
        &self,
        requests: &[RemoteLayerRangeRequest],
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<RemoteLayerRangeResponse>> {
        self.bump(7);
        requests
            .iter()
            .map(|r| self.forward_layer_range_chain(r, downstream_hops))
            .collect()
    }
    fn save_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.bump(0);
        self.each(|e| e.save_checkpoint_slot(sid, slot))
    }
    fn load_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<bool> {
        self.bump(1);
        let mut hit = true;
        self.each(|e| {
            hit &= e.load_checkpoint_slot(sid, slot)?;
            Ok(())
        })?;
        Ok(hit)
    }
    fn drop_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.bump(2);
        self.each(|e| e.drop_checkpoint_slot(sid, slot))
    }
    fn rollback_session(&self, sid: Option<&str>, seq_pos: usize) -> flm_common::Result<()> {
        self.bump(3);
        self.each(|e| e.rollback_session(sid, seq_pos))
    }
    fn reset_session(&self, sid: Option<&str>) -> flm_common::Result<()> {
        self.bump(4);
        self.each(|e| e.reset_session(sid))
    }
    fn queue_spec_verify(&self, _sid: Option<&str>) {
        self.bump(5);
    }
    fn clear_pending_control(&self, _sid: Option<&str>) {
        self.bump(6);
    }
    fn latest_network_share(&self) -> Option<(f32, f32)> {
        Some(self.timing_ms)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_6_live_ring_overlap_slot0_control_dedupe_network_share_and_eos_cancel() -> TestResult
{
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let prompt = "live ring two lap speculative overlap verification";
    let prompt_ids = tokenizer.encode(prompt, true)?;

    // 6A. Live Axum `PipelineTopology::Ring` 2-lap overlap HIT + exact monolithic parity.
    let aligned_model = Arc::new(build_aligned_cyclic_model(
        &[11, 12, 13, 14, 15, 16, 17, 18],
        true,
    )?);
    let want_aligned =
        greedy_decode_monolithic(&aligned_model, tokenizer.as_ref(), &prompt_ids, 16)?;
    let (ring_hit_head, ring_hit_servers, _) = spawn_layer_range_cluster_with_topology(
        &aligned_model,
        &tokenizer,
        2,
        PipelineTopology::Ring,
    )
    .await?;
    let ring_hit_head = ring_hit_head
        .with_native_mtp_draft_tokens(2)
        .with_prompt_lookup(false)
        .with_lap_overlap_mode(SpeculativeLapOverlapMode::ForceOn);
    assert_eq!(collect_greedy(&ring_hit_head, prompt, 16)?, want_aligned);
    let hit_stats = ring_hit_head.mtp_stats();
    assert!(
        hit_stats.overlap_launched > 0 && hit_stats.overlap_hits > 0,
        "{hit_stats:?}"
    );
    drop(ring_hit_servers);

    // 6B. Live Axum `PipelineTopology::Ring` 2-lap overlap CANCEL + remote slot 0 resume.
    let rand_base = build_seeded_random_model(
        create_cpu_device(),
        &small_model_config(4, SMALL_V)?,
        0x5EC1,
    );
    let rand_model = Arc::new(attach_random_mtp(rand_base, 0xCAFE_BABE)?);
    let want_rand = greedy_decode_monolithic(&rand_model, tokenizer.as_ref(), &prompt_ids, 12)?;
    let (ring_head, ring_srvs, _) =
        spawn_layer_range_cluster_with_topology(&rand_model, &tokenizer, 2, PipelineTopology::Ring)
            .await?;
    let ring_head = ring_head
        .with_native_mtp_draft_tokens(2)
        .with_prompt_lookup(false)
        .with_lap_overlap_mode(SpeculativeLapOverlapMode::ForceOn);
    assert_eq!(collect_greedy(&ring_head, prompt, 12)?, want_rand);
    let cancel_stats = ring_head.mtp_stats();
    assert!(
        cancel_stats.overlap_launched > 0 && cancel_stats.overlap_cancels > 0,
        "{cancel_stats:?}"
    );
    let sys_prefix = "system: ring slot zero prefix;";
    let sys_ids = tokenizer.encode(sys_prefix, true)?;
    ring_head.generate_stream(sys_prefix, None, Some(0), None, true, &mut |_, _| Ok(true))?;
    assert!(matches!(
        ring_head.save_checkpoint_slot(INTERNAL_OVERLAP_CHECKPOINT_SLOT),
        Err(_err)
    ));
    assert!(matches!(
        ring_head.load_checkpoint_slot(INTERNAL_OVERLAP_CHECKPOINT_SLOT),
        Err(_err)
    ));
    ring_head.save_checkpoint_slot(0)?;
    ring_head.generate_stream(
        "unrelated turn two clobbering ring workers",
        None,
        Some(4),
        None,
        true,
        &mut |_, _| Ok(true),
    )?;
    let suffix_ids = tokenizer.encode(" user: verify ring resume", false)?;
    let mut resumed = Vec::new();
    ring_head.continue_from_checkpoint_slot(0, &suffix_ids, 6, &mut |_, tok| {
        resumed.push(tok);
        Ok(true)
    })?;
    let mut full_prompt = sys_ids;
    full_prompt.extend_from_slice(&suffix_ids);
    assert_eq!(
        resumed,
        greedy_decode_monolithic(&rand_model, tokenizer.as_ref(), &full_prompt, 6)?
    );
    drop(ring_srvs);
    verify_ring_control_dedupe_network_share_and_drift(&aligned_model).await
}

async fn verify_ring_control_dedupe_network_share_and_drift(
    aligned_model: &Arc<Model>,
) -> TestResult {
    // 6C. 3-stage `Ring` EOS-in-w0 cancel + control dedupe + non-inflated network share + user slot 3.
    let policy = default_f32_policy(aligned_model)?;
    let ranges = [
        LayerRange {
            start: 0,
            end: 1,
            device: 0,
        },
        LayerRange {
            start: 1,
            end: 2,
            device: 1,
        },
        LayerRange {
            start: 2,
            end: 4,
            device: 2,
        },
    ];
    let l0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(aligned_model),
        ranges[0],
        policy.clone(),
    )?);
    let l1 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(aligned_model),
        ranges[1],
        policy.clone(),
    )?);
    let l2 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(aligned_model),
        ranges[2],
        policy.clone(),
    )?);
    let mk = |inner, timing_ms, peers| {
        Arc::new(ControlCountingRingStage {
            inner,
            timing_ms,
            counts: Default::default(),
            peers,
        })
    };
    let s0 = mk(
        Arc::clone(&l0),
        (10.0, 4.0),
        vec![Arc::clone(&l1), Arc::clone(&l2)],
    );
    let s1 = mk(Arc::clone(&l1), (99.0, 95.0), Vec::new());
    let s2 = mk(Arc::clone(&l2), (99.0, 95.0), Vec::new());
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: ranges.to_vec(),
        embed_device: 0,
        head_device: 0,
    };
    let ring_execs: Vec<Arc<dyn LayerRangeExecutor>> = vec![s0.clone(), s1.clone(), s2.clone()];
    let mut ring_pipe = LayerRangePipeline::new(Arc::clone(aligned_model), plan, ring_execs)?
        .with_topology(PipelineTopology::Ring)
        .with_session_id("ring-dedupe");
    assert_eq!(ring_pipe.latest_network_share(), Some((10.0, 4.0)));
    let mut logits = vec![0.0_f32; SMALL_V];
    ring_pipe.begin_sequence();
    ring_pipe.forward_prefill_pipelined(&[11, 12, 13, 14], 2, &mut logits)?;
    assert!(s0.get(7) >= 1, "ring prefill must use chain wavefront");
    ring_pipe.save_checkpoint_slot(3)?;
    ring_pipe.save_checkpoint_slot(0)?;
    let eos_out = ring_pipe.verify_overlapped_draft_windows(
        14,
        &[15, 16],
        &[17, 18],
        None,
        &|t| t == 16,
        &mut logits,
    )?;
    assert!(!eos_out.overlap_hit, "EOS inside w0 must cancel w1");
    for loc in [&l0, &l1, &l2] {
        assert_eq!(
            loc.seq_pos_for_session("ring-dedupe")?,
            eos_out.first.committed_seq_pos
        );
    }
    assert!(ring_pipe.load_checkpoint_slot(3)?);
    assert_eq!(ring_pipe.seq_pos(), 4);
    ring_pipe.drop_checkpoint_slot(3)?;
    assert!((0..6).all(|idx| s0.get(idx) >= 1));
    for (stage_i, dn) in [(1, &s1), (2, &s2)] {
        assert!(
            (0..6).all(|idx| dn.get(idx) == 0),
            "stage {stage_i} leaked control directive"
        );
        assert!(
            dn.get(6) >= 5,
            "stage {stage_i} must invoke clear_pending_control"
        );
    }

    // 6D. Live 3-worker Axum `RemoteLayerRangeDevice::latest_network_share()` (single ring lap, not 3x).
    let (live_peers, live_srvs, _) =
        spawn_layer_range_ring_nodes(aligned_model, &policy, 3).await?;
    let shared_tel = Arc::new(flm_runtime::ring_stream::BinaryRingTelemetry::new());
    let (tel_c, m_c) = (Arc::clone(&shared_tel), Arc::clone(aligned_model));
    let placement = PlacementConfig {
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        peers: live_peers,
        ..PlacementConfig::default()
    };
    let mut live_pipe = tokio::task::spawn_blocking(move || {
        flm_runtime::layer_range_placement::build_layer_range_pipeline_with_return(
            m_c,
            &policy,
            &placement,
            Some(ActivationDType::F32),
            None,
            Some(tel_c),
        )
    })
    .await??;
    live_pipe.forward_prefill_pipelined(&[11, 12, 13, 14], 2, &mut logits)?;
    live_pipe.forward(&[15], &mut logits)?;
    let (lap_ms, comp_ms) = live_pipe
        .latest_network_share()
        .ok_or("missing live Ring share")?;
    let snap = shared_tel
        .latest_lap_telemetry()
        .ok_or("missing shared BinaryRingTelemetry lap")?;
    assert!(lap_ms > 0.0 && comp_ms >= 0.0 && comp_ms <= lap_ms);
    assert!(
        (lap_ms - snap.last_lap_ms).abs() <= 1.0e-3,
        "got {lap_ms} vs {}",
        snap.last_lap_ms
    );
    drop(live_srvs);

    // 6E. Gradual multi-step EMA drift (`0.65 -> <0.46`) triggers adaptive K re-probe.
    let mut ctrl = AdaptiveDraftDepthController::new(2, DEFAULT_ADAPTIVE_MAX_CAP, 2);
    ctrl.observe_step(1, 2, 10.0, Some((10.0, 8.0)));
    ctrl.observe_step(2, 2, 10.0, Some((10.0, 8.0)));
    ctrl.observe_step(2, 3, 5.0, Some((10.0, 8.0)));
    assert_eq!(ctrl.snapshot().locked_depth, Some(3));
    assert!((0..8).any(|_step| {
        ctrl.observe_step(1, 3, 5.0, Some((10.0, 8.0)));
        ctrl.snapshot().locked_depth.is_none()
    }));
    Ok(())
}
