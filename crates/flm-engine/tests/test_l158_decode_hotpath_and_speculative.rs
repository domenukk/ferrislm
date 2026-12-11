// verification-level: V5
//! `L158.C.1` / `L158.C.2` / `L158.C.3`: Integration & Gate R tests for:
//! 1. `L158.C.1` / `L172.A.1`: Single-fence decode command submission (`DECODE_REPLAY_ENABLED` defaults to `true`
//!    unless opted out via `FLM_DECODE_REPLAY=0` or `set_decode_replay_enabled(false)`, and replay
//!    recording submits once without a redundant post-native secondary fence).
//! 2. `L158.C.2`: GPU-resident `DSA` sparse `MLA` decode kernel (`mla_decode_dsa_kernel` with
//!    `@binding(4) selected_positions` and `MlaAttention::record` `DSA` scratch projection + gather).
//! 3. `L158.C.3`: Batched $M = K + 1$ GPU speculative verification via `forward_batch_all_logits`,
//!    GPU-resident `ExternalModelDrafter` (`session.force_cpu == false`), and `[speculative].enabled = true`
//!    entrypoint wiring (`PromptLookupDrafter` / `MtpDrafter`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{GenerationConfig, HeadCount, MlaSpec, Result, Shape};
use flm_engine::{
    Drafter, Engine, SamplingOptions, SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, is_decode_replay_enabled, reset_decode_replay_cache,
            set_decode_replay_enabled,
        },
    },
    prefill,
    speculative::{
        ExternalDraftConfig, ExternalModelDrafter, SpeculativeOptions, is_speculative_enabled,
        reset_speculative_batched_verify_calls, select_speculative_generator_with_enabled,
        set_speculative_enabled, speculative_batched_verify_calls,
    },
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, Model},
    modules::mla::{DsaLightningIndexer, DsaSpec, mla_sparse_decode_cpu},
};
use flm_ops::{
    GpuTensor,
    kernels::mla::{
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM,
        MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, MlaDecodeDsaArgs, compile_mla_decode_dsa_kernel,
        compile_mla_kernels_for_dims, mla_decode_cpu, mla_decode_dsa_cpu, mla_decode_dsa_gpu,
    },
};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn setup_lavapipe_model(num_layers: usize) -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed on Lavapipe"));
    let spec = TinyModelSpec {
        num_layers,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.eos_token_id = flm_common::types::TokenId::new(999_999);
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        3_u64,
    );
    for layer in &mut model.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &mut layer.mlp {
            for expert in &mut moe.experts {
                expert.up_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.up_proj.in_features,
                    expert.up_proj.out_features,
                    expert.up_proj.group_size,
                );
                expert.gate_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.gate_proj.in_features,
                    expert.gate_proj.out_features,
                    expert.gate_proj.group_size,
                );
                expert.down_proj = flm_model::modules::linear::QuantLinear::zeros_with_group_size(
                    expert.down_proj.in_features,
                    expert.down_proj.out_features,
                    expert.down_proj.group_size,
                );
            }
        }
    }
    (ctx, config, model)
}

fn setup_test_tokenizer() -> Arc<BpeTokenizer> {
    let mut vocab = std::collections::HashMap::new();
    vocab.insert("<unk>".to_owned(), 0);
    vocab.insert("<s>".to_owned(), 1);
    Arc::new(
        BpeTokenizer::from_vocab_and_merges(
            &vocab,
            Vec::<((u32, u32), (u32, u32))>::new(),
            Some(999_999),
            Some(1),
            None,
        )
        .with_unk_token(flm_common::TokenId::new(0))
        .expect("mock unk token valid"),
    )
}

#[test]
fn test_l158_decode_single_fence_no_double_submit() -> Result<()> {
    // 1. Default policy (L172.A.1): unless FLM_DECODE_REPLAY=0 or set_decode_replay_enabled(false) was called,
    //    is_decode_replay_enabled() defaults to true.
    assert!(
        is_decode_replay_enabled(),
        "L172.A.1: decode replay must default to true when FLM_DECODE_REPLAY is unset"
    );

    let (_ctx, _config, model) = setup_lavapipe_model(2);
    let tokenizer = setup_test_tokenizer();
    let engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())?;

    set_decode_replay_enabled(false);
    let mut state_direct = SessionState::for_model(&engine.model);
    let mut logits_direct = vec![0.0_f32; engine.model.config.vocab_size];
    decode_step(&engine.model, 7, &mut state_direct, &mut logits_direct)?;
    decode_step(&engine.model, 11, &mut state_direct, &mut logits_direct)?;

    // 2. Default replay path: single-fence submission on cache miss (recording) and cache hit (replay)
    //    must produce bit-identical logits to the direct single-fence path.
    set_decode_replay_enabled(true);
    assert!(is_decode_replay_enabled());
    reset_decode_replay_cache();

    let mut state_replay = SessionState::for_model(&engine.model);
    let mut logits_replay = vec![0.0_f32; engine.model.config.vocab_size];
    decode_step(&engine.model, 7, &mut state_replay, &mut logits_replay)?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "First replay-enabled decode step must record dispatches in a single fence"
    );
    decode_step(&engine.model, 11, &mut state_replay, &mut logits_replay)?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "Second replay-enabled decode step must replay with 0 new dispatches"
    );

    assert_eq!(
        logits_direct, logits_replay,
        "L158.C.1: single-fence direct decode and single-fence replay decode must be bit-identical"
    );

    // Restore default
    set_decode_replay_enabled(true);
    Ok(())
}

#[test]
fn test_l158_mla_dsa_indexed_gather_parity() -> Result<()> {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed on Lavapipe"));

    let mla_spec = MlaSpec {
        num_heads: HeadCount::new(MLA_NUM_HEADS),
        q_lora_rank: 256,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
    };
    let num_heads = MLA_NUM_HEADS;
    let qk_head_dim = MLA_QK_HEAD_DIM;
    let kv_lora_rank = MLA_KV_LORA_RANK;
    let latent_dim = MLA_LATENT_CACHE_DIM;
    let v_head_dim = MLA_V_HEAD_DIM;
    let seq_len = 6usize;

    let mut q = vec![0.0_f32; num_heads * qk_head_dim];
    for (i, val) in q.iter_mut().enumerate() {
        let phase = match u16::try_from(i % 23).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *val = (f32::from(phase) - 11.0) * 0.05;
    }

    let mut kv_cache = vec![0.0_f32; seq_len * latent_dim];
    for (i, val) in kv_cache.iter_mut().enumerate() {
        let phase = match u16::try_from((i * 7 + 3) % 29).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *val = (f32::from(phase) - 14.0) * 0.04;
    }

    let head_proj_stride = MLA_QK_NOPE_DIM + v_head_dim;
    let mut kv_b_proj = vec![0.0_f32; num_heads * head_proj_stride * kv_lora_rank];
    for (i, val) in kv_b_proj.iter_mut().enumerate() {
        let phase = match u16::try_from((i * 5 + 1) % 19).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        *val = (f32::from(phase) - 9.0) * 0.03;
    }

    // 1. Sparse subset selected_positions (k_idx = 3 out of seq_len = 6)
    let selected_positions: [u32; 3] = [1, 3, 5];
    let mut out_cpu_dsa = vec![0.0_f32; num_heads * v_head_dim];
    mla_decode_dsa_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        &selected_positions,
        &mut out_cpu_dsa,
    );

    let mut out_cpu_sparse_ref = vec![0.0_f32; num_heads * v_head_dim];
    mla_sparse_decode_cpu(
        &mla_spec,
        &q,
        &kv_cache,
        &kv_b_proj,
        seq_len,
        &selected_positions,
        &mut out_cpu_sparse_ref,
    );

    let dsa_kernel = compile_mla_decode_dsa_kernel(ctx.as_ref())?;
    let q_gpu = GpuTensor::from_f32(Arc::clone(&ctx), Shape::from([num_heads, qk_head_dim]), &q)?;
    let kv_gpu = GpuTensor::from_f32(
        Arc::clone(&ctx),
        Shape::from([seq_len, latent_dim]),
        &kv_cache,
    )?;
    let kv_b_gpu = GpuTensor::from_f32(
        Arc::clone(&ctx),
        Shape::from([num_heads * head_proj_stride, kv_lora_rank]),
        &kv_b_proj,
    )?;
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(&ctx), Shape::from([num_heads, v_head_dim]))?;
    let sel_pos_gpu = GpuTensor::from_u32(
        Arc::clone(&ctx),
        Shape::from([selected_positions.len()]),
        &selected_positions,
    )?;

    mla_decode_dsa_gpu(
        dsa_kernel.as_ref(),
        &MlaDecodeDsaArgs {
            q: &q_gpu,
            kv_cache: &kv_gpu,
            kv_b_proj: &kv_b_gpu,
            selected_positions: &sel_pos_gpu,
            out: &out_gpu,
            cached_seq_len: seq_len,
            selected_count: selected_positions.len(),
        },
    )?;
    let gpu_dsa_result = out_gpu.read_f32()?;

    let max_diff_sparse = gpu_dsa_result
        .iter()
        .zip(out_cpu_sparse_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_sparse <= 1e-5,
        "L158.C.2: mla_decode_dsa_gpu sparse gather must match mla_sparse_decode_cpu (max_diff={max_diff_sparse})"
    );
    let max_diff_cpu_dsa = gpu_dsa_result
        .iter()
        .zip(out_cpu_dsa.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_cpu_dsa <= 1e-5,
        "L158.C.2: mla_decode_dsa_gpu must match mla_decode_dsa_cpu (max_diff={max_diff_cpu_dsa})"
    );

    // 2. Dense limit (selected_positions = 0..seq_len) must match dense mla_decode_cpu
    let all_positions: Vec<u32> = (0..u32::try_from(seq_len).unwrap_or(6)).collect();
    let mut out_dense_cpu = vec![0.0_f32; num_heads * v_head_dim];
    mla_decode_cpu(&q, &kv_cache, &kv_b_proj, seq_len, &mut out_dense_cpu);

    let all_pos_gpu = GpuTensor::from_u32(
        Arc::clone(&ctx),
        Shape::from([all_positions.len()]),
        &all_positions,
    )?;
    let out_dense_gpu_tensor =
        GpuTensor::alloc_f32(Arc::clone(&ctx), Shape::from([num_heads, v_head_dim]))?;
    mla_decode_dsa_gpu(
        dsa_kernel.as_ref(),
        &MlaDecodeDsaArgs {
            q: &q_gpu,
            kv_cache: &kv_gpu,
            kv_b_proj: &kv_b_gpu,
            selected_positions: &all_pos_gpu,
            out: &out_dense_gpu_tensor,
            cached_seq_len: seq_len,
            selected_count: all_positions.len(),
        },
    )?;
    let out_dense_dsa_gpu = out_dense_gpu_tensor.read_f32()?;
    let max_diff_dense = out_dense_dsa_gpu
        .iter()
        .zip(out_dense_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_dense <= 1e-5,
        "L158.C.2: mla_decode_dsa_gpu at k_idx == seq_len must match dense mla_decode_cpu (max_diff={max_diff_dense})"
    );

    // 3. Verify compile_mla_kernels_for_dims populates custom.decode_dsa and that a GPU Model with
    //    dsa_indexer attached records and executes decode_step through GraphRecorder::record_mla.
    let custom = compile_mla_kernels_for_dims(ctx.as_ref(), 4, 24, 16, 8, 16, 64)?;
    assert_eq!(
        custom.decode_dsa.id().as_str(),
        "mla_decode_dsa",
        "compile_mla_kernels_for_dims must populate decode_dsa with mla_decode_dsa"
    );

    let spec = TinyModelSpec {
        num_layers: 2,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.hidden_size = 64;
    config.q_lora_rank = 64;
    config.kv_lora_rank = 64;
    config.eos_token_id = flm_common::types::TokenId::new(999_999);

    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_0158_D5A0,
    );
    let dsa_spec = DsaSpec::new(4, 16, 2);
    let mut attached_dsa = false;
    for layer in &mut model.layers {
        if let AttentionModule::Mla(mla) = &mut layer.attention {
            mla.dsa_indexer = Some(DsaLightningIndexer::zeros(
                mla.hidden_size,
                mla.q_a_proj.out_features,
                dsa_spec,
                mla.rope_theta,
            ));
            attached_dsa = true;
        }
    }
    assert!(attached_dsa, "Model must contain an MlaAttention layer");
    model = Model::new(
        Arc::clone(&model.context),
        model.config.clone(),
        model.plans.clone(),
        model.word_embeddings,
        model.layers,
        model.norm,
        model.lm_head,
    );

    let mut dsa_state = SessionState::for_model(&model);
    let mut dsa_logits = vec![0.0_f32; model.config.vocab_size];
    for tok in [3_u32, 5, 7, 9] {
        decode_step(&model, tok, &mut dsa_state, &mut dsa_logits)?;
    }
    assert!(
        dsa_logits.iter().all(|v| v.is_finite()),
        "L158.C.2: GPU decode_step with dsa_indexer attached must produce finite logits"
    );

    Ok(())
}

#[test]
fn test_l158_gpu_batched_speculative_verify() -> Result<()> {
    let (_ctx, _config, model) = setup_lavapipe_model(2);
    assert!(
        model
            .context
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none(),
        "Test model must reside on Lavapipe GPU device"
    );
    let model_arc = Arc::new(model);
    let tokenizer = setup_test_tokenizer();
    let engine = Engine::new(
        Arc::clone(&model_arc),
        tokenizer,
        GenerationConfig::default(),
    )?;
    let prompt = [1_u32, 2, 3, 4, 1, 2, 3, 4];

    // 1. Verify ExternalModelDrafter keeps session on GPU (session.force_cpu == false)
    let mut ext_drafter =
        ExternalModelDrafter::with_digest(Arc::clone(&model_arc), 0x42, 0x42, 3, 1, 0.0)?;
    assert!(
        !ext_drafter.session().force_cpu,
        "L158.C.3: ExternalModelDrafter must keep draft session on GPU (force_cpu == false)"
    );
    ext_drafter.reset();
    assert!(
        !ext_drafter.session().force_cpu,
        "L158.C.3: ExternalModelDrafter::reset must preserve force_cpu == false"
    );
    let proposed = ext_drafter.propose(&prompt, 2)?;
    assert_eq!(
        proposed.len(),
        2,
        "GPU-resident ExternalModelDrafter must propose requested draft tokens"
    );

    // 2. Verify [speculative].enabled = true attaches PromptLookupDrafter without external draft model
    set_speculative_enabled(true);
    assert!(is_speculative_enabled());
    let greedy_opts =
        SamplingOptions::from_generation_config(&GenerationConfig::default(), None, true);
    let spec_gen_opt = select_speculative_generator_with_enabled(
        &engine,
        &prompt,
        None,
        None,
        ExternalDraftConfig::default(),
        SpeculativeOptions {
            cfg_override: None,
            max_tokens: Some(8),
            seed: None,
            greedy: true,
        },
        true,
    )?;
    assert!(
        spec_gen_opt.is_some(),
        "L158.C.3: select_speculative_generator_with_enabled(..., true) must attach a drafter when [speculative].enabled = true"
    );
    set_speculative_enabled(false);

    // 3. Verify GPU speculative verification calls forward_batch_all_logits (1 batched verification pass
    //    per round instead of K + 1 sequential decode_step calls) and matches M = 1 greedy decode 100%.
    let gen_len = 16usize;

    let mut baseline_session = engine.create_session()?;
    assert!(!baseline_session.force_cpu);
    let mut baseline_logits = vec![0.0_f32; engine.model.config.vocab_size];
    prefill(
        &engine.model,
        &prompt,
        &mut baseline_session,
        None,
        &mut baseline_logits,
    )?;
    let mut baseline_tokens = Vec::with_capacity(gen_len);
    for _ in 0..gen_len {
        let next_tok = baseline_session.sample_token_step_with_workspace(
            &mut baseline_logits,
            &baseline_session.token_history,
            &greedy_opts,
            None,
            None,
        )?;
        decode_step(
            &engine.model,
            next_tok,
            &mut baseline_session,
            &mut baseline_logits,
        )?;
        baseline_tokens.push(next_tok);
    }

    reset_speculative_batched_verify_calls();
    let gpu_drafter =
        ExternalModelDrafter::with_digest(Arc::clone(&model_arc), 0x42, 0x42, 4, 1, 0.0)?;
    let mut spec_gen = engine.speculative_generator(
        &prompt,
        Box::new(gpu_drafter),
        4,
        SpeculativeOptions {
            cfg_override: None,
            max_tokens: Some(gen_len),
            seed: greedy_opts.seed,
            greedy: true,
        },
    )?;
    let spec_tokens: Vec<u32> = spec_gen.by_ref().collect::<Result<Vec<u32>>>()?;

    assert!(
        speculative_batched_verify_calls() > 0,
        "L158.C.3: GPU speculative decoding must invoke batched forward_batch_all_logits verification"
    );
    assert_eq!(
        spec_tokens, baseline_tokens,
        "L158.C.3: GPU batched M = K + 1 speculative verification must be 100% token-identical to M = 1 decode"
    );
    assert_eq!(
        spec_gen.session().step,
        prompt.len() + gen_len,
        "L158.C.3: GPU KV cache length after speculative decode must equal prompt_len + gen_len with zero leaked draft rows"
    );

    Ok(())
}
