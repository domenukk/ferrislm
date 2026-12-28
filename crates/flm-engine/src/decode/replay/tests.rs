//! Unit tests for secondary command-buffer decode replay (`L172.A.1`).

use std::sync::{Arc, atomic::Ordering};

use flm_common::Result;
use flm_model::{ModelConfig, model::Model};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use flm_testkit::gpu::skip_without_vulkan;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::{ComputeDevice, vulkan::Context};

use super::{
    AdapterSet, DECODE_REPLAY_ENABLED, DECODE_REPLAY_EXPLICIT, DecodeReplayKey,
    GLOBAL_REPLAY_CACHE, REPLAY_UNIT_TEST_MUTEX, ReplayGraphKey,
    check_capacity_growth_and_invalidate, decode_replay_invalidations_total,
    dispatches_recorded_last_step, is_decode_replay_enabled, lock_unpoisoned,
    reset_decode_replay_cache, reset_decode_replay_invalidations_total, set_decode_replay_enabled,
    set_session_active_adapter, submissions_last_step,
};
use crate::{
    decode::decode_step, state::SessionState, state_machine::drivers::build_seeded_random_model,
};

const TEST_ADAPTER_ALPHA: &str = "test_adapter_alpha";
const TEST_CAP: usize = 256;
const SEED_KDA: u64 = 0x5EED_1721;
const SEED_HYBRID: u64 = 0x5EED_1722;
const KDA_TOKENS: [u32; 4] = [3, 11, 29, 47];
const HYBRID_TOKENS: [u32; 4] = [5, 19, 37, 61];
const ADAPTER_STEP_TOKEN: u32 = 73;
const TINY_KDA_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"hidden_size":64,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":256,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"rope_theta":10000.0,"full_attention_interval":8,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":32}}"#;
const TINY_HYBRID_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"hidden_size":64,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":256,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"rope_theta":10000.0,"full_attention_interval":2,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":32}}"#;
/// The real `edge0-8b` `config.json` (`BailingMoeV3ForCausalLM`) scaled down to a dense KDA
/// layer 0 plus two KDA + routed `MoE` layers with an un-gated shared expert, so decode records
/// `gather_qmv_mr16`, `swiglu_down_proj_mr16` and the fused `moe_combine_residual` epilogue.
///
/// `layer_group_size: 0` selects an all-KDA trunk (`BailingConfig::is_mla_layer`): replay is
/// deliberately not eligible for MLA layers that keep `kv_b` on MLA-Q4 devices, so an MLA layer
/// would make this test fall back to direct decode and cover nothing.
const TINY_BAILING_MOE_JSON: &str = r#"{"architectures":["BailingMoeV3ForCausalLM"],"attention_dropout":0.0,"embedding_dropout":0.0,"eos_token_id":2,"expert_swiglu_limit_list":null,"first_k_dense_replace":1,"gated_attention_proj_granularity_type":"head_wise","group_norm_size":1,"head_dim":128,"hidden_act":"silu","hidden_size":256,"intermediate_size":256,"kda_lower_bound":-5,"kda_safe_gate":true,"kv_lora_rank":64,"layer_group_size":0,"linear_silu":true,"max_position_embeddings":256,"max_window_layers":3,"moe_intermediate_size":128,"moe_router_enable_expert_bias":true,"moe_shared_expert_intermediate_size":128,"mtp_loss_scaling_factor":0,"mtp_use_kda":false,"n_group":8,"no_kda_lora":true,"norm_topk_prob":true,"num_attention_heads":2,"num_experts":16,"num_experts_per_tok":8,"num_hidden_layers":3,"num_key_value_heads":2,"num_kv_heads_for_linear_attn":0,"num_nextn_predict_layers":0,"num_shared_experts":1,"output_dropout":0.0,"output_router_logits":false,"pad_token_id":1,"partial_rotary_factor":0.5,"q_lora_rank":64,"qk_head_dim":192,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"rms_norm_eps":1e-06,"rope_interleave":true,"rope_parameters":{"partial_rotary_factor":0.5,"rope_theta":10000.0,"rope_type":"default"},"rope_theta":10000.0,"rotary_dim":64,"routed_scaling_factor":2.5,"router_dtype":"fp32","scale_router_input":false,"score_function":"sigmoid","scoring_func":"sigmoid","seq_aux":true,"share_expert_swiglu_limit_list":null,"short_conv_kernel_size":4,"tie_word_embeddings":false,"topk_group":4,"topk_method":"noaux_tc","up_proj_norm":false,"use_bias":false,"use_cache":false,"use_kda_lora":false,"use_mla_nope":false,"use_nGPT":false,"use_qk_norm":true,"use_qkv_bias":false,"v_head_dim":128,"value_norm":false,"vocab_size":128,"pregate_enabled":false}"#;
const SEED_MOE: u64 = 0x5EED_1723;
const MOE_TOKENS: [u32; 4] = [7, 23, 41, 89];

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            skip_without_vulkan(&err.to_string());
            None
        }
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn parity(
    ctx: Arc<dyn ComputeDevice>,
    json: &str,
    seed: u64,
    toks: [u32; 4],
) -> Result<(Model, SessionState, [usize; 4])> {
    let cfg = ModelConfig::from_json_str(json).map_err(super::capture::vk_err)?;
    let m = build_seeded_random_model(ctx, &cfg, seed);
    set_session_active_adapter(None);
    let run = |replay: bool| -> Result<(SessionState, Vec<Vec<f32>>, [usize; 4])> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let (mut st, mut outs, mut rec) = (SessionState::for_model(&m), Vec::new(), [0; 4]);
        for (r, tok) in rec.iter_mut().zip(toks) {
            let mut logits = vec![0.0_f32; m.config.vocab_size];
            decode_step(&m, tok, &mut st, &mut logits)?;
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            *r = dispatches_recorded_last_step();
        }
        Ok((st, outs, rec))
    };
    let (_st_off, refs, _rec_off) = run(false)?;
    let (st_on, got, rec) = run(true)?;
    assert_eq!(got, refs);
    Ok((m, st_on, rec))
}

#[test]
fn test_default_enabled_and_replay_graph_key_invalidation() {
    let guard = lock_unpoisoned(&REPLAY_UNIT_TEST_MUTEX);
    DECODE_REPLAY_EXPLICIT.store(false, Ordering::Relaxed);
    DECODE_REPLAY_ENABLED.store(true, Ordering::Relaxed);
    assert!(is_decode_replay_enabled());
    let dk = DecodeReplayKey::default();
    let k0 = ReplayGraphKey::new(dk.clone(), TEST_CAP, 0, 7);
    assert_ne!(k0, ReplayGraphKey::new(dk, TEST_CAP, 2, 7));
    drop(guard);
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_pure_kda_and_hybrid_gqa_secondary_replay_bit_exact() -> Result<()> {
    let guard = lock_unpoisoned(&REPLAY_UNIT_TEST_MUTEX);
    let stats = || {
        let cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        match cache_guard.as_ref() {
            Some(cache) => cache.vk.stats,
            None => [0; 4],
        }
    };
    let Some(ctx) = acquire_vulkan_device() else {
        return Ok(());
    };
    let (_m0, _s0, kda_rec) = parity(ctx, TINY_KDA_JSON, SEED_KDA, KDA_TOKENS)?;
    let [misses, hits, lists, sec_d] = stats();
    assert_eq!((misses, hits, lists, kda_rec), (1, 3, 1, [sec_d, 0, 0, 0]));

    let Some(ctx) = acquire_vulkan_device() else {
        return Ok(());
    };
    let (m_hyb, mut st_hyb, hyb_rec) = parity(ctx, TINY_HYBRID_JSON, SEED_HYBRID, HYBRID_TOKENS)?;
    let [h_misses, h_hits, h_lists, h_sec_d] = stats();
    assert!(h_sec_d > 0);
    assert_eq!(
        (h_misses, h_hits, h_lists, hyb_rec),
        (1, 3, 1, [h_sec_d, 0, 0, 0])
    );

    set_session_active_adapter(Some(AdapterSet::with_adapter_id(TEST_ADAPTER_ALPHA)));
    let mut adapted = vec![0.0_f32; m_hyb.config.vocab_size];
    decode_step(&m_hyb, ADAPTER_STEP_TOKEN, &mut st_hyb, &mut adapted)?;
    let [post_m, _h, _l, _s] = stats();
    assert_eq!((decode_replay_invalidations_total(), post_m), (1, 2));
    check_capacity_growth_and_invalidate(Some(1), Some(TEST_CAP));
    set_session_active_adapter(None);
    decode_step(&m_hyb, ADAPTER_STEP_TOKEN, &mut st_hyb, &mut adapted)?;
    assert_eq!(decode_replay_invalidations_total(), 3);
    drop(guard);
    Ok(())
}

/// Vulkan secondary replay must bind the recorder's own multi-row `MoE` (`ROW_LANES` 16 / 32) and
/// fused `moe_combine_residual` pipelines; binding the 1-row registry kernels against the
/// multi-row grids (the pre-fix behaviour) leaves most expert rows uncomputed and breaks parity.
///
/// Run once by default (`SG32` on desktop) and once with `FLM_FORCE_SG16_ROWS=1` to cover the
/// Mali `SG16` replay path.
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_bailing_kda_moe_secondary_replay_bit_exact() -> Result<()> {
    let guard = lock_unpoisoned(&REPLAY_UNIT_TEST_MUTEX);
    let Some(ctx) = acquire_vulkan_device() else {
        return Ok(());
    };
    let (m, _st, rec) = parity(ctx, TINY_BAILING_MOE_JSON, SEED_MOE, MOE_TOKENS)?;
    assert!(
        m.layers
            .iter()
            .filter(|l| matches!(l.mlp, flm_model::model::MlpModule::Moe(_)))
            .count()
            == 2,
        "tiny Bailing trunk must build two routed MoE layers"
    );
    let [misses, hits, lists, sec_d] = {
        let cache_guard = lock_unpoisoned(&GLOBAL_REPLAY_CACHE);
        cache_guard.as_ref().map_or([0; 4], |cache| cache.vk.stats)
    };
    assert!(
        sec_d > 0,
        "MoE decode must replay through secondary buffers"
    );
    assert_eq!((misses, hits, lists, rec), (1, 3, 1, [sec_d, 0, 0, 0]));
    drop(guard);
    Ok(())
}
