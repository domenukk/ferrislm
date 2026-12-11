// verification-level: V5
//! Integration tests for `L120.A.1` (`DFlash`, `DFlash2`, `DSpark`), `L120.B.1` (`MtpDrafter` neural `MtpModule` chaining),
//! and `L120.C.1` (`SpeculativeCascadeDrafter` 3-tier preemption).
#![cfg(test)]

use flm_engine::speculative::{
    Drafter, MtpDrafter,
    cascade::{SpeculativeCascadeDrafter, SpeculativeTier},
};
use flm_model::modules::{
    dflash::{
        DEFAULT_CONF_MIN_CLASS_S, DEFAULT_CONF_MIN_RESIDENT, DFlash2DepthwiseConv,
        DFlashArchitecture, DFlashConfig, DFlashSidecarModule, DSparkMarkovSelector,
        SharedTargetVocabView, truncate_block_by_confidence,
    },
    mtp::MtpModule,
};

#[test]
fn test_shared_vocab_zero_extra_bytes_and_feature_fusion() {
    let hidden_size = 8usize;
    let target_hidden_size = 8usize;
    let vocab_size = 16usize;
    let embed_tokens = vec![0.125_f32; vocab_size * hidden_size];
    let lm_head = vec![0.25_f32; vocab_size * hidden_size];
    let vocab = SharedTargetVocabView::new(&embed_tokens, &lm_head, hidden_size, vocab_size);

    assert_eq!(vocab.extra_vocab_bytes(), 0);
    assert_eq!(vocab.embed_token(3).len(), hidden_size);
    assert_eq!(
        vocab.project_logits(&vec![1.0_f32; hidden_size]).len(),
        vocab_size
    );

    let cfg = DFlashConfig::new(
        DFlashArchitecture::DFlashV2,
        vec![1, 4, 7],
        hidden_size,
        target_hidden_size,
        vocab_size,
        6,
    );
    let sidecar = DFlashSidecarModule::from_seeded_weights(cfg, 42);
    let h1 = vec![0.5_f32; target_hidden_size];
    let h4 = vec![-0.25_f32; target_hidden_size];
    let h7 = vec![0.75_f32; target_hidden_size];
    let fused = sidecar.fuse_target_layer_features(&[&h1, &h4, &h7]);
    assert_eq!(fused.len(), hidden_size);
    assert!(fused.iter().any(|&v| v.abs() > 1e-5));
}

#[test]
fn test_dflash2_dynamic_depthwise_conv() {
    let hidden_size = 8usize;
    let block_len = 4usize;
    let dw = DFlash2DepthwiseConv::from_seeded_weights(hidden_size, 3, 123);
    let mut block_in = Vec::with_capacity(block_len * hidden_size);
    for pos in 0..block_len {
        for c in 0..hidden_size {
            let idx_u16 = u16::try_from(pos * hidden_size + c + 1).expect("test index fits in u16");
            let val = f32::from(idx_u16) * 0.1;
            block_in.push(val);
        }
    }
    let block_out = dw.forward_dynamic_depthwise(&block_in, block_len);
    assert_eq!(block_out.len(), block_len * hidden_size);
    assert_ne!(block_out, block_in);
}

#[test]
fn test_dspark_markov_selector_avoids_greedy_trap() {
    let hidden_size = 4usize;
    let rank = 4usize;
    let vocab_size = 4usize;

    // Craft embeddings for tokens 0, 1, 2, 3 so transition (1 -> 2) has a strong positive bilinear alignment
    // while greedy token 0 at pos 0 has a strong negative transition to all tokens at pos 1.
    let mut embed_tokens = vec![0.0_f32; vocab_size * hidden_size];
    // Token 0: [1, 0, 0, 0]
    embed_tokens[0] = 1.0;
    // Token 1: [0, 1, 0, 0]
    embed_tokens[hidden_size + 1] = 1.0;
    // Token 2: [0, 1, 0, 0]
    embed_tokens[2 * hidden_size + 1] = 1.0;
    // Token 3: [0, 0, 1, 0]
    embed_tokens[3 * hidden_size + 2] = 1.0;

    let lm_head = embed_tokens.clone();
    let vocab = SharedTargetVocabView::new(&embed_tokens, &lm_head, hidden_size, vocab_size);

    // Identity Wq and Wk except feature 0 is negated in Wk (penalizing token 0 -> token 0/2)
    // and feature 1 is strongly amplified (rewarding token 1 -> token 2).
    let mut wq = vec![0.0_f32; rank * hidden_size];
    let mut wk = vec![0.0_f32; rank * hidden_size];
    wq[0] = 2.0;
    wk[0] = -4.0;
    wq[hidden_size + 1] = 4.0;
    wk[hidden_size + 1] = 4.0;

    let selector = DSparkMarkovSelector::new(
        vec![1.0_f32; hidden_size],
        vec![1.0_f32; hidden_size],
        wq,
        wk,
        hidden_size,
        rank,
    );

    let block_hidden = vec![0.0_f32; 2 * hidden_size];
    // At pos 0, token 0 is slightly preferred by unary logprobs (-0.1 vs -0.2 for token 1).
    // Greedy argmax picks token 0, but Viterbi joint selector picks [1, 2] due to high transition score S(1 -> 2).
    let candidate_ids = vec![vec![0u32, 1u32], vec![0u32, 2u32]];
    let candidate_logprobs = vec![vec![-0.10_f32, -0.20_f32], vec![-0.15_f32, -0.20_f32]];

    let (selected, confs) = selector.select_joint_block_path(
        &block_hidden,
        &candidate_ids,
        &candidate_logprobs,
        &vocab,
    );
    assert_eq!(selected, vec![1u32, 2u32]);
    assert_eq!(confs.len(), 2);
    assert!(confs[0] > 0.5 && confs[1] > 0.5);
}

#[test]
fn test_confidence_truncation_resident_vs_class_s() {
    let tokens = vec![10u32, 11, 12, 13, 14];
    let confs = vec![0.91_f32, 0.75, 0.55, 0.45, 0.30];

    let (res_toks, res_confs) =
        truncate_block_by_confidence(&tokens, &confs, DEFAULT_CONF_MIN_RESIDENT);
    assert_eq!(res_toks, vec![10, 11, 12, 13]);
    assert_eq!(res_confs.len(), 4);

    let (s_toks, s_confs) = truncate_block_by_confidence(&tokens, &confs, DEFAULT_CONF_MIN_CLASS_S);
    assert_eq!(s_toks, vec![10, 11]);
    assert_eq!(s_confs.len(), 2);
}

#[test]
fn test_mtp_drafter_neural_module_chained_drafting() {
    let d_model = 8usize;
    let vocab_size = 16usize;
    let mtp_mod = MtpModule::seeded(d_model, vocab_size, 2026);
    let shared_embed = mtp_mod.embed_tokens.clone();
    let shared_lm_head = mtp_mod.lm_head.weight.clone();

    let mut drafter =
        MtpDrafter::new(vocab_size, d_model).with_mtp_module(mtp_mod, shared_embed, shared_lm_head);
    let hidden_t = vec![0.35_f32; d_model];
    let chained = drafter.draft_chained_mtp(&hidden_t, 5, 2);
    assert_eq!(chained.len(), 2);
    assert!(chained.iter().all(|&tok| (tok as usize) < vocab_size));
}

#[test]
fn test_speculative_cascade_three_tier_preemption() {
    let d_model = 8usize;
    let vocab_size = 16usize;

    let mtp_mod = MtpModule::seeded(d_model, vocab_size, 77);
    let shared_embed = mtp_mod.embed_tokens.clone();
    let shared_lm_head = mtp_mod.lm_head.weight.clone();

    let mtp_drafter =
        MtpDrafter::new(vocab_size, d_model).with_mtp_module(mtp_mod, shared_embed, shared_lm_head);

    let mut cascade = SpeculativeCascadeDrafter::new().with_mtp_drafter(mtp_drafter);

    let h0 = vec![0.25_f32; d_model];
    let h1 = vec![-0.15_f32; d_model];
    let tapped: Vec<&[f32]> = vec![&h0, &h1];

    // 1. Tier-0 preemption: history has a 3-token repeated suffix `[1, 2, 3]` followed by `[4, 5, 6]`.
    let history_with_repeat = vec![1u32, 2, 3, 4, 5, 6, 9, 1, 2, 3];
    let tier0_res = cascade.draft_with_tier_report(&history_with_repeat, &tapped, 4, false);
    assert_eq!(tier0_res.tier_used, SpeculativeTier::PromptLookup);
    assert_eq!(tier0_res.tokens, vec![4u32, 5, 6, 9]);

    // 2. Tier-1 (`Mtp`): no 3-token suffix match in history routes to `MtpDrafter::draft_chained_mtp` (`D = 2`).
    let unique_history = vec![1u32, 3, 5, 7, 9, 11];
    let tier1_res = cascade.draft_with_tier_report(&unique_history, &tapped, 2, false);
    assert_eq!(tier1_res.tier_used, SpeculativeTier::Mtp);
    assert_eq!(tier1_res.tokens.len(), 2);
    assert_eq!(tier1_res.confidences.len(), 2);
    assert!(
        tier1_res
            .confidences
            .iter()
            .all(|&p| p > 0.0 && p <= 1.0 && (p - 0.85_f32).abs() > 1e-4),
        "MTP confidences must come from mtp.draft_prob(i), not hardcoded 0.85: {:?}",
        tier1_res.confidences
    );

    // Verify `Drafter` trait implementation on `SpeculativeCascadeDrafter`.
    let trait_draft = cascade.draft(&history_with_repeat, 3);
    assert_eq!(trait_draft, vec![4u32, 5, 6]);
    cascade.on_verification_round(2, 3);
    cascade.reset();
    assert_eq!(cascade.last_tier_used(), None);
}

fn build_dspark_safetensors_bytes(
    d: usize,
    k_layers: usize,
    d_target: usize,
    rank: usize,
) -> Vec<u8> {
    let fc_elems = d * k_layers * d_target;
    let norm_elems = d;
    let sel_elems = rank * d;
    let dw_elems = d * d;

    let fc_bytes: Vec<u8> = (0..fc_elems)
        .flat_map(|i| {
            let v = u16::try_from((i % 17) + 1).map_or(0.05_f32, f32::from) * 0.02_f32;
            v.to_le_bytes()
        })
        .collect();
    let norm_bytes: Vec<u8> =
        std::iter::repeat_n(half::f16::from_f32(1.0_f32).to_le_bytes(), norm_elems)
            .flatten()
            .collect();
    let w_query_bytes: Vec<u8> = (0..sel_elems)
        .flat_map(|i| {
            let v = u16::try_from((i % 13) + 1).map_or(0.1_f32, f32::from) * 0.05_f32;
            half::bf16::from_f32(v).to_le_bytes()
        })
        .collect();
    let w_key_bytes: Vec<u8> = (0..sel_elems)
        .flat_map(|i| {
            let v = u16::try_from((i % 11) + 1).map_or(0.1_f32, f32::from) * 0.04_f32;
            v.to_le_bytes()
        })
        .collect();
    let dw1_bytes: Vec<u8> = (0..dw_elems)
        .flat_map(|i| {
            let v = u16::try_from((i % 7) + 1).map_or(0.1_f32, f32::from) * 0.03_f32;
            v.to_le_bytes()
        })
        .collect();
    let dw2_bytes: Vec<u8> = (0..dw_elems)
        .flat_map(|i| {
            let v = u16::try_from((i % 5) + 1).map_or(0.1_f32, f32::from) * 0.03_f32;
            v.to_le_bytes()
        })
        .collect();

    let mut payload = Vec::new();
    let o0 = 0usize;
    payload.extend_from_slice(&fc_bytes);
    let o1 = payload.len();
    payload.extend_from_slice(&norm_bytes);
    let o2 = payload.len();
    payload.extend_from_slice(&w_query_bytes);
    let o3 = payload.len();
    payload.extend_from_slice(&w_key_bytes);
    let o4 = payload.len();
    payload.extend_from_slice(&dw1_bytes);
    let o5 = payload.len();
    payload.extend_from_slice(&dw2_bytes);
    let o6 = payload.len();

    let header_json = format!(
        r#"{{"dflash.fc.weight":{{"dtype":"F32","shape":[{d},{in_f}],"data_offsets":[{o0},{o1}]}},"dflash.output_norm_enc.weight":{{"dtype":"F16","shape":[{d}],"data_offsets":[{o1},{o2}]}},"dflash.selector.wq.weight":{{"dtype":"BF16","shape":[{rank},{d}],"data_offsets":[{o2},{o3}]}},"dflash.selector.wk.weight":{{"dtype":"F32","shape":[{rank},{d}],"data_offsets":[{o3},{o4}]}},"dflash.dw_fc1.weight":{{"dtype":"F32","shape":[{d},{d}],"data_offsets":[{o4},{o5}]}},"dflash.dw_fc2.weight":{{"dtype":"F32","shape":[{d},{d}],"data_offsets":[{o5},{o6}]}}}}"#,
        in_f = k_layers * d_target,
    );
    let header_len = match u64::try_from(header_json.len()) {
        Ok(len) => len,
        Err(err) => panic!("header_json length overflow: {err}"),
    };
    let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_json.as_bytes());
    out.extend_from_slice(&payload);
    out
}

fn build_minimal_test_model(
    vocab_size: usize,
    hidden_size: usize,
) -> flm_common::Result<flm_model::model::Model> {
    use flm_model::{
        ModelConfig,
        model::Model,
        modules::{
            linear::{QuantBuffer, QuantLinear},
            norm::RmsNorm,
        },
    };

    let ctx = flm_engine::select_compute_device(flm_engine::DevicePreference::Auto)?;
    let mut config = ModelConfig::from_json_str(
        r#"{"eos_token_id": 2, "first_k_dense_replace": 0, "head_dim": 128, "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 256, "layer_group_size": 1, "max_position_embeddings": 4096, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64, "n_group": 1, "num_attention_heads": 4, "num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 0, "num_key_value_heads": 4, "qk_head_dim": 128, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rotary_dim": 128, "routed_scaling_factor": 1.0, "score_function": "sigmoid", "topk_group": 1, "topk_method": "greedy", "v_head_dim": 128, "vocab_size": 32}"#,
    )?;
    let group_size = 64usize;
    let in_features = hidden_size.max(group_size);
    config.vocab_size = vocab_size;
    config.hidden_size = in_features;
    config.num_hidden_layers = 0;

    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(group_size);
    let quant_lin = QuantLinear {
        in_features,
        out_features: vocab_size,
        group_size,
        w_q: QuantBuffer::from(vec![0x8888_8888_u32; vocab_size * words_per_row]),
        scales: QuantBuffer::from(vec![
            half::bf16::from_f32(0.1_f32);
            vocab_size * groups_per_row
        ]),
        biases: QuantBuffer::from(vec![half::bf16::ZERO; vocab_size * groups_per_row]),
        device_weights: None,
    };
    let norm = RmsNorm::new(in_features, 1e-6, vec![1.0_f32; in_features]);
    Ok(Model::new(
        ctx,
        config,
        Vec::new(),
        quant_lin.clone(),
        Vec::new(),
        norm,
        quant_lin,
    ))
}

#[test]
fn test_dflash_from_safetensors_and_generate_class_s_moe_union_pipeline() -> flm_common::Result<()>
{
    use std::collections::HashMap;

    use flm_engine::{
        SamplingOptions, SessionState,
        speculative::{
            SpeculativeDepthController, SpeculativeDrafterChoice, StreamingHealthSnapshot,
            generate::{
                KdaStateAnchorController, SpeculativeEngineMetrics, SpeculativeKvCache,
                SpeculativeRollbackPolicy, SpeculativeVerifyContext,
                verify_speculative_draft_batch_with_class_s_moe_union,
            },
        },
    };
    use flm_model::modules::{
        linear::Linear,
        prerouter::{BatchedPrerouter, FeatureTopKMode, PrerouterHead},
    };

    let d = 8usize;
    let k_layers = 2usize;
    let d_target = 8usize;
    let rank = 4usize;
    let vocab_size = 64usize;
    let st_bytes = build_dspark_safetensors_bytes(d, k_layers, d_target, rank);

    let mut cfg = DFlashConfig::new(
        DFlashArchitecture::DSpark,
        vec![0, 1],
        d,
        d_target,
        vocab_size,
        6,
    );
    cfg.selector_rank = rank;
    cfg.conf_min_resident = 0.0;
    cfg.conf_min_class_s = 0.0;

    let sidecar = DFlashSidecarModule::from_safetensors(&st_bytes, cfg)?;
    assert_eq!(sidecar.config.selector_rank, rank);
    assert!(sidecar.dw_conv.is_some());
    assert!(sidecar.selector.is_some());

    let shared_embed: Vec<f32> = (0..(vocab_size * d))
        .map(|i| u16::try_from((i % 19) + 1).map_or(0.1_f32, f32::from) * 0.05_f32)
        .collect();
    let shared_lm_head = shared_embed.clone();

    let tapped_a = [vec![0.8_f32; d_target], vec![-0.4_f32; d_target]];
    assert_eq!(tapped_a.len(), 2);
    assert_eq!(sidecar.config.block_size, 6);

    let mtp_mod = MtpModule::seeded(d, vocab_size, 101);
    let mtp_drafter =
        MtpDrafter::new(vocab_size, d).with_mtp_module(mtp_mod, shared_embed, shared_lm_head);
    let mut cascade = SpeculativeCascadeDrafter::new().with_mtp_drafter(mtp_drafter);

    let model = build_minimal_test_model(vocab_size, 64)?;
    let mut session = SessionState::for_model(&model);
    session.token_history = vec![2u32, 5, 9, 14];
    let mut logits = vec![0.0_f32; vocab_size];
    if let Some(slot) = logits.get_mut(4) {
        *slot = 10.0_f32;
    }
    let sampling_options = SamplingOptions {
        greedy: true,
        ..SamplingOptions::default()
    };
    let mut kv_cache = SpeculativeKvCache::from_session(&session);
    let mut kda_state = KdaStateAnchorController::new();
    let policy = SpeculativeRollbackPolicy::default();
    let mut engine_metrics = SpeculativeEngineMetrics::default();

    let mut verify_ctx = SpeculativeVerifyContext {
        model: &model,
        state: &mut session,
        current_logits: &mut logits,
        sampling_options: &sampling_options,
        kv_cache: &mut kv_cache,
        kda_state: &mut kda_state,
        policy: &policy,
        engine_metrics: &mut engine_metrics,
    };

    let mut depth_controller = SpeculativeDepthController::new(8);
    let health = StreamingHealthSnapshot::new(0.94, 1, 0.05);
    let num_experts = 4usize;
    let feat_dim = d + 2 * num_experts;
    let fc1 = Linear::new(feat_dim, 4, vec![0.05_f32; 4 * feat_dim], None);
    let fc2 = Linear::new(4, num_experts, vec![0.05_f32; num_experts * 4], None);
    let shortcut = Linear::new(
        feat_dim,
        num_experts,
        vec![0.05_f32; num_experts * feat_dim],
        None,
    );
    let head0 = PrerouterHead::new(0, shortcut, fc1, fc2, FeatureTopKMode::Executed);
    let mut heads_map = HashMap::new();
    heads_map.insert(0usize, head0);
    let prerouter = BatchedPrerouter::from_heads_map(&heads_map);
    let tapped_refs: Vec<&[f32]> = tapped_a.iter().map(Vec::as_slice).collect();

    let report = verify_speculative_draft_batch_with_class_s_moe_union(
        &mut verify_ctx,
        &mut cascade,
        &mut depth_controller,
        &health,
        &tapped_refs,
        &prerouter,
    )?;

    assert!(report.recommended_depth >= 4);
    assert_eq!(report.drafter_choice, SpeculativeDrafterChoice::DSpark);
    assert_eq!(report.cascade_draft.tier_used, SpeculativeTier::Mtp);
    assert_ne!(report.cascade_draft.tokens.len(), 0);
    assert!(report.prefetch_batch.is_lba_sorted());
    assert_ne!(report.union_plan.unique_union_experts.len(), 0);
    assert!(report.union_plan.ssd_io_amortization_factor >= 1.0);
    assert_eq!(
        report.soft_miss_compensations.len(),
        1 + report.cascade_draft.tokens.len()
    );
    assert!(report.soft_miss_compensations[0].eps_soft.abs() < 1e-6);
    assert!(report.dual_rollback.kda_restored);
    assert_ne!(report.round.tokens.len(), 0);
    Ok(())
}

#[test]
fn test_mtp_and_dflash_checkpoint_loading_rejects_missing_or_short_tensors()
-> flm_common::Result<()> {
    use std::collections::HashMap;

    use flm_model::modules::mtp::{MtpConfig, MtpTensorNames};

    let d = 8usize;
    let vocab = 16usize;
    let cfg = MtpConfig::new(d, vocab);
    let inter = cfg.intermediate_size;
    let names = MtpTensorNames::for_nextn_layer(0);

    let mut tensors = HashMap::new();
    tensors.insert(names.enorm.clone(), vec![1.0_f32; d]);
    tensors.insert(names.hnorm.clone(), vec![1.0_f32; d]);
    tensors.insert(names.eh_proj.clone(), vec![0.05_f32; d * 2 * d]);
    tensors.insert(names.input_layernorm.clone(), vec![1.0_f32; d]);
    tensors.insert(names.q_proj.clone(), vec![0.12_f32; d * d]);
    tensors.insert(names.k_proj.clone(), vec![0.11_f32; d * d]);
    tensors.insert(names.v_proj.clone(), vec![0.13_f32; d * d]);
    tensors.insert(names.o_proj.clone(), vec![0.14_f32; d * d]);
    tensors.insert(names.post_attention_layernorm.clone(), vec![1.0_f32; d]);
    tensors.insert(names.gate_proj.clone(), vec![0.07_f32; inter * d]);
    tensors.insert(names.up_proj.clone(), vec![0.08_f32; inter * d]);
    tensors.insert(names.down_proj.clone(), vec![0.09_f32; d * inter]);
    tensors.insert(names.shared_head_norm.clone(), vec![1.0_f32; d]);
    tensors.insert(names.embed_tokens.clone(), vec![0.25_f32; vocab * d]);
    tensors.insert(names.lm_head.clone(), vec![0.15_f32; vocab * d]);

    let loaded_mtp = MtpModule::try_from_checkpoint_tensors(cfg, &names, &tensors)?;
    assert_eq!(loaded_mtp.q_proj.weight, vec![0.12_f32; d * d]);
    assert_eq!(loaded_mtp.gate_proj.weight, vec![0.07_f32; inter * d]);
    assert_eq!(loaded_mtp.lm_head.weight, vec![0.15_f32; vocab * d]);

    let drafter_from_ckpt = MtpDrafter::from_checkpoint_tensors(cfg, &names, &tensors)?;
    assert_eq!(
        drafter_from_ckpt
            .module()
            .expect("attached MTP module")
            .o_proj
            .weight,
        vec![0.14_f32; d * d]
    );

    // Truncated q_proj tensor must fail loudly with Error::InvalidShape (no cyclic padding or PRNG fallback)
    let mut bad_tensors = tensors.clone();
    bad_tensors.insert(names.q_proj.clone(), vec![0.12_f32; d * d - 1]);
    let shape_err = MtpModule::try_from_checkpoint_tensors(cfg, &names, &bad_tensors)
        .expect_err("truncated MTP tensor must fail with InvalidShape");
    assert!(matches!(shape_err, flm_common::Error::InvalidShape(_)));

    // Missing gate_proj tensor must fail loudly with Error::MissingTensor
    let mut missing_tensors = tensors;
    missing_tensors.remove(&names.gate_proj);
    let missing_err = MtpModule::try_from_checkpoint_tensors(cfg, &names, &missing_tensors)
        .expect_err("missing MTP tensor must fail with MissingTensor");
    assert!(matches!(missing_err, flm_common::Error::MissingTensor(_)));

    // DFlashSidecarModule::from_safetensors must fail with InvalidShape when fc_fusion shape mismatches config
    let st_bytes = build_dspark_safetensors_bytes(d, 2, d, 4);
    let mismatched_cfg = DFlashConfig::new(
        DFlashArchitecture::DSpark,
        vec![0, 1, 2], // 3 layers instead of 2 -> expected_fc = d * 3 * d != d * 2 * d
        d,
        d,
        vocab,
        4,
    );
    let dflash_err = DFlashSidecarModule::from_safetensors(&st_bytes, mismatched_cfg)
        .expect_err("mis-sized DFlash fc.weight must fail with InvalidShape instead of cycling");
    assert!(matches!(dflash_err, flm_common::Error::InvalidShape(_)));

    Ok(())
}
