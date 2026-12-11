// verification-level: V5
//! V5 Vulkan GPU integration tests for `L180.C` `DecodeReplayCache` coverage expansion across
//! dynamic Split-K MLA boundaries, `MultiChunkSlotPool`, deterministic seeded stochastic GPU
//! sampling (`temperature > 0`), compressed GQA KV caches (`Bf16`/`Fp8E4m3`/`Q4_0`), and DSA.
#![cfg(all(test, feature = "vulkan", not(target_arch = "wasm32")))]

use std::{
    fmt::Display,
    sync::{Arc, Mutex, PoisonError},
};

use flm_common::{AttentionKind, Error, ExpertId, KvPrecision, LayerIdx, Result, SlotId};
use flm_engine::{
    SessionState,
    decode::{
        decode_replay_invalidations_total, decode_step, dispatches_recorded_last_step,
        replay::{reset_decode_replay_cache, set_session_active_adapter},
        reset_decode_replay_invalidations_total, set_decode_replay_enabled, submissions_last_step,
    },
    sampling::SamplingOptions,
    state_machine::drivers::build_seeded_random_model,
    stream_init::model_layer_expert_counts,
};
use flm_model::{
    ModelConfig, QUANT_GROUP_SIZE,
    model::{AttentionModule, LayerState, MlpModule, Model},
    modules::{
        gqa::{
            GqaKvCache, KvLayout,
            cache::{GqaKvPrecision, RING_CAPACITY_ALIGNMENT},
        },
        linear::QuantLinear,
        lora::LoraDelta,
        mla::dsa::{DsaLightningIndexer, DsaSpec, IndexerKvCache},
        norm::RmsNorm,
    },
};
use flm_stream::{MultiChunkSlotPool, ResidencyManager, SlotPool};
use gpu_compute::{ComputeDevice, vulkan::Context};

static REPLAY_TEST_LOCK: Mutex<()> = Mutex::new(());

const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;
const LCG_INV_U16: f32 = 1.0 / 65_536.0;

const BIT_EXACT_TOL: f32 = 0.0;
const TIGHT_GPU_TOL: f32 = 1e-6;
const COMPRESSED_KV_CPU_PARITY_TOL: f32 = 2e-2;

const SPLITK_CAP: usize = 544;
const SPLITK_BOUNDARY_1_PRE: usize = 255;
const SPLITK_BOUNDARY_1_STEPS: [u32; 5] = [11, 23, 37, 53, 71];
const SPLITK_BOUNDARY_2_PRE: usize = 511;
const SPLITK_BOUNDARY_2_STEPS: [u32; 5] = [13, 29, 43, 61, 83];
const MLA_STD_KV_RANK: usize = 512;
const MLA_STD_ROPE_DIM: usize = 64;
const MLA_STD_NUM_HEADS: usize = 16;
const MLA_STD_NOPE_DIM: usize = 128;
const MLA_STD_V_DIM: usize = 128;
const NIBBLES_PER_WORD: usize = 8;
const NIBBLE_BITS: usize = 4;
const Q4_LEVELS: u8 = 16;
const Q4_MAX_LEVEL: f32 = 15.0;
const BUNDLE_ALIGN_BYTES: usize = 256;

const MULTICHUNK_SLOTS_PER_CHUNK_TARGET: usize = 5;
const MULTICHUNK_ALT_SLOTS_PER_CHUNK: usize = 7;
const MULTICHUNK_MIN_CHUNKS: usize = 3;
const MULTICHUNK_ALT_MIN_CHUNKS: usize = 2;
const MULTICHUNK_TOKENS: [u32; 5] = [5, 17, 41, 67, 97];

const STOCH_STEPS: usize = 10;
const STOCH_PREFILL_TOKENS: [u32; 2] = [9, 17];
const STOCH_FIRST_DECODE_TOK: u32 = 29;
const STOCH_TEMP: f32 = 0.85;
const STOCH_ALT_TEMP: f32 = 1.35;
const STOCH_TOP_K: usize = 16;
const STOCH_TOP_P: f32 = 0.9;
const STOCH_MIN_DISTINCT: usize = 3;
const STOCH_SEED_ALPHA: u64 = 0x180C_5EED_A11C;
const STOCH_SEED_BETA: u64 = 0x180C_5EED_B0B9;

const GQA_KV_TOKENS: [u32; 6] = [3, 19, 31, 47, 73, 101];

const DSA_INDEX_N_HEADS: u32 = 4;
const DSA_INDEX_HEAD_DIM: u32 = 64;
const DSA_INDEX_TOPK: u32 = 3;
const DSA_NORM_EPS: f32 = 1e-6;
const DSA_ROPE_THETA: f64 = 10_000.0;
const DSA_TOKENS: [u32; 7] = [7, 15, 27, 45, 63, 81, 109];

const SEED_SPLITK: u64 = 0x180C_D001;
const SEED_MULTICHUNK: u64 = 0x180C_D002;
const SEED_STOCH: u64 = 0x180C_D003;
const SEED_GQA_KV: u64 = 0x180C_D004;
const SEED_DSA_CUSTOM: u64 = 0x180C_D005;
const SEED_DSA_STD: u64 = 0x180C_D006;
const SEED_CACHE_LAT: u64 = 0xCA5E_1001;
const SEED_CACHE_PE: u64 = 0xCA5E_2002;
const SEED_RING_GQA: u64 = 0x180C_D007;
const SEED_MLA_PREC: u64 = 0x180C_D008;
const SEED_HYBRID_SWA_MLA: u64 = 0x180C_D009;
const SEED_CACHE_K: u64 = 0xCA5E_3003;
const SEED_CACHE_V: u64 = 0xCA5E_4004;
const SEED_CACHE_IDX_K: u64 = 0xCA5E_5005;

const F32_RING_CPU_PARITY_TOL: f32 = 2e-4;
const MLA_FP8_GPU_PARITY_TOL: f32 = 1e-5;
const RING_GQA_WINDOW: usize = RING_CAPACITY_ALIGNMENT;
const RING_GQA_PRE_TOKENS: usize = 255;
const RING_GQA_POST_WRAP_PRE: usize = 258;
const RING_GQA_WRAP_STEPS: [u32; 6] = [5, 19, 37, 61, 89, 113];
const RING_GQA_VNORM_EPS: f32 = 1e-6;
const HYBRID_SWA_WINDOW: usize = 16;
const HYBRID_GROWTH_INIT_CAP: usize = 258;
const HYBRID_SHORT_PRE: usize = 15;
const HYBRID_SHORT_INIT_CAP: usize = 18;
const HYBRID_WRAP_STEPS: [u32; 6] = [9, 25, 41, 59, 79, 103];
const HYBRID_DSA_TOPK: u32 = 8;

const GQA_RING_JSON: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":128,"num_hidden_layers":1,"vocab_size":128,"max_position_embeddings":320,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"rms_norm_eps":1e-5,"rope_theta":10000.0}"#;

const HYBRID_MLA_BASE_JSON: &str = r#"{"architectures":["DeepseekV3ForCausalLM"],"model_type":"deepseek_v3","hidden_size":128,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":544,"intermediate_size":128,"moe_intermediate_size":128,"num_attention_heads":16,"num_key_value_heads":16,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":2,"q_lora_rank":64,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;

const STD_MLA_JSON: &str = r#"{"architectures":["DeepseekV3ForCausalLM"],"model_type":"deepseek_v3","hidden_size":128,"num_hidden_layers":1,"vocab_size":128,"max_position_embeddings":544,"intermediate_size":128,"moe_intermediate_size":128,"num_attention_heads":16,"num_key_value_heads":16,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":1,"q_lora_rank":64,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;

const CUSTOM_MLA_JSON: &str = r#"{"architectures":["DeepseekV3ForCausalLM"],"model_type":"deepseek_v3","hidden_size":128,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":128,"intermediate_size":128,"moe_intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":4,"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":2,"q_lora_rank":64,"kv_lora_rank":64,"qk_nope_head_dim":64,"qk_rope_head_dim":64,"v_head_dim":64,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;

const MULTICHUNK_MOE_JSON: &str = r#"{"architectures":["BailingMoeV3ForCausalLM"],"attention_dropout":0.0,"embedding_dropout":0.0,"eos_token_id":2,"expert_swiglu_limit_list":null,"first_k_dense_replace":1,"gated_attention_proj_granularity_type":"head_wise","group_norm_size":1,"head_dim":64,"hidden_act":"silu","hidden_size":128,"intermediate_size":128,"kda_lower_bound":-5,"kda_safe_gate":true,"kv_lora_rank":64,"layer_group_size":0,"linear_silu":true,"max_position_embeddings":128,"max_window_layers":3,"moe_intermediate_size":128,"moe_router_enable_expert_bias":true,"moe_shared_expert_intermediate_size":128,"mtp_loss_scaling_factor":0,"mtp_use_kda":false,"n_group":4,"no_kda_lora":true,"norm_topk_prob":true,"num_attention_heads":2,"num_experts":8,"num_experts_per_tok":4,"num_hidden_layers":3,"num_key_value_heads":2,"num_kv_heads_for_linear_attn":0,"num_nextn_predict_layers":0,"num_shared_experts":1,"output_dropout":0.0,"output_router_logits":false,"pad_token_id":1,"partial_rotary_factor":0.5,"q_lora_rank":64,"qk_head_dim":128,"qk_nope_head_dim":64,"qk_rope_head_dim":64,"rms_norm_eps":1e-6,"rope_interleave":true,"rope_parameters":{"partial_rotary_factor":0.5,"rope_theta":10000.0,"rope_type":"default"},"rope_theta":10000.0,"rotary_dim":64,"routed_scaling_factor":2.0,"router_dtype":"fp32","scale_router_input":false,"score_function":"sigmoid","scoring_func":"sigmoid","seq_aux":true,"share_expert_swiglu_limit_list":null,"short_conv_kernel_size":4,"tie_word_embeddings":false,"topk_group":2,"topk_method":"noaux_tc","up_proj_norm":false,"use_bias":false,"use_cache":false,"use_kda_lora":false,"use_mla_nope":false,"use_nGPT":false,"use_qk_norm":true,"use_qkv_bias":false,"v_head_dim":64,"value_norm":false,"vocab_size":128,"pregate_enabled":false}"#;

const GQA_HYBRID_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"hidden_size":128,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"rope_theta":10000.0,"full_attention_interval":2,"linear_conv_kernel_dim":4,"linear_key_head_dim":64,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":64}}"#;

const GQA_PURE_JSON: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":128,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"rms_norm_eps":1e-5,"rope_theta":10000.0}"#;

fn err_msg(err: impl Display) -> Error {
    Error::Compute(err.to_string())
}

fn with_replay_lock<F: FnOnce() -> Result<()>>(body: F) -> Result<()> {
    let guard = REPLAY_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    set_session_active_adapter(None);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();
    let res = body();
    set_session_active_adapter(None);
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    drop(guard);
    res
}

fn vulkan_ctx() -> Result<Arc<dyn ComputeDevice>> {
    static SHARED_CTX: std::sync::OnceLock<Arc<dyn ComputeDevice>> = std::sync::OnceLock::new();
    if let Some(existing) = SHARED_CTX.get() {
        return Ok(Arc::clone(existing));
    }
    let created: Arc<dyn ComputeDevice> = Arc::new(Context::new().map_err(err_msg)?);
    if let Err(_race) = SHARED_CTX.set(Arc::clone(&created)) {
        return Ok(created);
    }
    Ok(created)
}

fn seeded_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        let [_, _, _, _, _, _, b6, b7] = s.to_le_bytes();
        let unit = f32::from(u16::from_le_bytes([b6, b7])) * LCG_INV_U16;
        out.push((unit * 2.0 - 1.0) * scale);
    }
    out
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs.iter()).fold(0.0_f32, |acc, (&a, &b)| {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite logit {a} vs {b}"
        );
        acc.max((a - b).abs())
    })
}

fn assert_single_capture_then_zero_dispatches(recs: &[usize], context: &str) {
    let Some((&first, rest)) = recs.split_first() else {
        assert!(
            !recs.is_empty(),
            "empty recorded-dispatch log for {context}"
        );
        return;
    };
    assert!(
        first > 0,
        "{context}: first step must capture secondary buffer"
    );
    assert!(
        rest.iter().all(|&count| count == 0),
        "{context}: replay hits must record 0 host dispatches, got {recs:?}"
    );
}

fn nearest_q4_nibble(scaled: f32) -> u32 {
    let mut best = 0_u8;
    let mut best_err = f32::INFINITY;
    for level in 0..Q4_LEVELS {
        let err = (scaled - f32::from(level)).abs();
        if err < best_err {
            best_err = err;
            best = level;
        }
    }
    u32::from(best)
}

fn build_seeded_quant_linear(in_feat: usize, out_feat: usize, seed: u64, amp: f32) -> QuantLinear {
    assert!(in_feat.is_multiple_of(QUANT_GROUP_SIZE));
    let raw = seeded_vec(seed, out_feat * in_feat, amp);
    let total_groups = raw.len().div_euclid(QUANT_GROUP_SIZE);
    let mut w_q = Vec::with_capacity(raw.len().div_euclid(NIBBLES_PER_WORD));
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for grp in raw.as_chunks::<QUANT_GROUP_SIZE>().0 {
        let lo = grp.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale_bf = half::bf16::from_f32((hi - lo) / Q4_MAX_LEVEL);
        let bias_bf = half::bf16::from_f32(lo);
        scales.push(scale_bf);
        biases.push(bias_bf);
        let scale_val = scale_bf.to_f32();
        let bias_val = bias_bf.to_f32();
        let inv = if scale_val > 0.0 {
            1.0 / scale_val
        } else {
            0.0
        };
        for word_vals in grp.as_chunks::<NIBBLES_PER_WORD>().0 {
            let mut word = 0_u32;
            for (lane, &val) in word_vals.iter().enumerate() {
                word |= nearest_q4_nibble((val - bias_val) * inv) << (lane * NIBBLE_BITS);
            }
            w_q.push(word);
        }
    }
    QuantLinear::new(in_feat, out_feat, QUANT_GROUP_SIZE, w_q, scales, biases)
}

fn build_seeded_dsa_indexer(hidden: usize, q_rank: usize, seed: u64) -> DsaLightningIndexer {
    let spec = DsaSpec {
        index_n_heads: DSA_INDEX_N_HEADS,
        index_head_dim: DSA_INDEX_HEAD_DIM,
        index_topk: DSA_INDEX_TOPK,
    };
    let wq_b = build_seeded_quant_linear(q_rank, spec.query_total_dim(), seed ^ 0x11, 0.25);
    let wk = build_seeded_quant_linear(hidden, spec.key_dim(), seed ^ 0x22, 0.25);
    let n_heads = spec.index_n_heads as usize;
    let weights_proj = build_seeded_quant_linear(hidden, n_heads, seed ^ 0x33, 0.35);
    let norm_w: Vec<f32> = seeded_vec(seed ^ 0x44, spec.key_dim(), 0.2)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect();
    let k_norm = RmsNorm::new(spec.key_dim(), DSA_NORM_EPS, norm_w);
    DsaLightningIndexer::new(spec, wq_b, wk, k_norm, weights_proj, DSA_ROPE_THETA)
}

fn seed_mla_cache_history(
    state: &mut SessionState,
    ctx: &dyn ComputeDevice,
    pre_tokens: usize,
) -> Result<()> {
    let lat = seeded_vec(SEED_CACHE_LAT, pre_tokens * MLA_STD_KV_RANK, 0.25);
    let pe = seeded_vec(SEED_CACHE_PE, pre_tokens * MLA_STD_ROPE_DIM, 0.25);
    for ls in &mut state.model_state.layers {
        if let LayerState::Mla(cache) = ls {
            for (lat_row, pe_row) in lat
                .as_chunks::<MLA_STD_KV_RANK>()
                .0
                .iter()
                .zip(pe.as_chunks::<MLA_STD_ROPE_DIM>().0.iter())
            {
                cache.push(lat_row, pe_row);
            }
            cache.allocate_device(ctx, SPLITK_CAP)?;
        }
    }
    state.step = pre_tokens;
    Ok(())
}

fn verify_mla_splitk_boundary(
    model: &Model,
    pre_tokens: usize,
    steps: [u32; 5],
    tol: f32,
) -> Result<()> {
    let run = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut state = SessionState::for_model(model);
        seed_mla_cache_history(&mut state, model.context.as_ref(), pre_tokens)?;
        let mut outs = Vec::with_capacity(steps.len());
        let mut recs = Vec::with_capacity(steps.len());
        for tok in steps {
            let mut logits = vec![0.0_f32; model.config.vocab_size];
            decode_step(model, tok, &mut state, &mut logits)?;
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            recs.push(dispatches_recorded_last_step());
        }
        Ok((outs, recs))
    };
    let (eager_outs, _) = run(false)?;
    let (replay_outs, replay_recs) = run(true)?;
    assert_single_capture_then_zero_dispatches(&replay_recs, "dynamic Split-K boundary");
    assert_eq!(decode_replay_invalidations_total(), 0);
    for (idx, (got, want)) in replay_outs.iter().zip(&eager_outs).enumerate() {
        let diff = max_abs_diff(got, want);
        assert!(
            diff <= tol,
            "Split-K MLA replay diverged at seq_len={}: diff={diff} > {tol}",
            pre_tokens + idx + 1
        );
    }
    Ok(())
}

/// Verifies dynamic Split-K MLA replay crosses `1 -> 2` (`256 -> 257`) and `2 -> 3` (`512 -> 513`)
/// splits without recapture across both `mla_decode_reduce_q4` and dense `mla_decode_reduce`.
#[test]
fn test_l180c_replay_dynamic_splitk_mla_q4_and_dense_boundaries() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let cfg = ModelConfig::from_json_str(STD_MLA_JSON).map_err(err_msg)?;
        let q4_model = build_seeded_random_model(Arc::clone(&ctx), &cfg, SEED_SPLITK);
        verify_mla_splitk_boundary(
            &q4_model,
            SPLITK_BOUNDARY_1_PRE,
            SPLITK_BOUNDARY_1_STEPS,
            TIGHT_GPU_TOL,
        )?;
        verify_mla_splitk_boundary(
            &q4_model,
            SPLITK_BOUNDARY_2_PRE,
            SPLITK_BOUNDARY_2_STEPS,
            TIGHT_GPU_TOL,
        )?;

        let mut dense_model = build_seeded_random_model(ctx, &cfg, SEED_SPLITK ^ 0x77);
        if let Some(layer) = dense_model.layers.first_mut()
            && let AttentionModule::Mla(ref mut mla) = layer.attention
        {
            let out_dim = MLA_STD_NUM_HEADS * (MLA_STD_NOPE_DIM + MLA_STD_V_DIM);
            let rank = flm_model::constants::LORA_RANK;
            mla.kv_b_lora = Some(LoraDelta::new(
                "model.layers.0.self_attn.kv_b_proj",
                MLA_STD_KV_RANK,
                out_dim,
                seeded_vec(SEED_SPLITK ^ 0x88, rank * MLA_STD_KV_RANK, 0.05),
                seeded_vec(SEED_SPLITK ^ 0x99, out_dim * rank, 0.05),
            )?);
        }
        verify_mla_splitk_boundary(
            &dense_model,
            SPLITK_BOUNDARY_1_PRE,
            SPLITK_BOUNDARY_1_STEPS,
            BIT_EXACT_TOL,
        )?;
        verify_mla_splitk_boundary(
            &dense_model,
            SPLITK_BOUNDARY_2_PRE,
            SPLITK_BOUNDARY_2_STEPS,
            BIT_EXACT_TOL,
        )
    })
}

fn build_populated_multichunk_pool(
    model: &Model,
    slots_per_chunk_target: usize,
) -> Result<(Arc<dyn SlotPool>, ResidencyManager)> {
    let layer_counts = model_layer_expert_counts(model);
    let total_experts: usize = layer_counts.iter().sum();
    let sample_bundle = model
        .layers
        .iter()
        .find_map(|layer| match &layer.mlp {
            MlpModule::Moe(moe) => moe.experts.first().map(|expert| {
                let b = expert.as_bundle_ref();
                [
                    b.gate_w.len(),
                    b.gate_s.len(),
                    b.gate_b.len(),
                    b.up_w.len(),
                    b.up_s.len(),
                    b.up_b.len(),
                    b.down_w.len(),
                    b.down_s.len(),
                    b.down_b.len(),
                ]
                .into_iter()
                .map(|sz| sz.next_multiple_of(BUNDLE_ALIGN_BYTES))
                .sum::<usize>()
            }),
            MlpModule::Dense(_) => None,
        })
        .ok_or_else(|| Error::InvalidShape("expected MoE layer".to_owned()))?;
    let max_chunk_bytes =
        sample_bundle.next_multiple_of(BUNDLE_ALIGN_BYTES) * slots_per_chunk_target;
    let pool: Arc<dyn SlotPool> = Arc::new(
        MultiChunkSlotPool::new_device_with_mapping(
            model.context.as_ref(),
            total_experts,
            sample_bundle,
            max_chunk_bytes,
            true,
            1,
        )
        .map_err(err_msg)?,
    );
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    let mut base_slot = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        let l_idx = LayerIdx::new(layer_idx);
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let slot_id = SlotId::new(base_slot + (moe.num_experts - 1 - exp_idx));
            let bytes = pool
                .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                .map_err(err_msg)?;
            assert!(bytes > 0);
            residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot_id);
        }
        base_slot += moe.num_experts;
    }
    assert!(residency.is_fully_resident());
    Ok((pool, residency))
}

/// Verifies `MultiChunkSlotPool` (`num_chunks() >= 3`) secondary replay matches both non-replay
/// multi-chunk and static GPU execution, and invalidates on chunk-geometry change.
#[test]
fn test_l180c_replay_multichunk_slot_pool_parity_and_invalidation() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let cfg = ModelConfig::from_json_str(MULTICHUNK_MOE_JSON).map_err(err_msg)?;
        let model = build_seeded_random_model(ctx, &cfg, SEED_MULTICHUNK);

        set_decode_replay_enabled(false);
        let mut static_state = SessionState::for_model(&model);
        let mut static_outs = Vec::with_capacity(MULTICHUNK_TOKENS.len());
        for tok in MULTICHUNK_TOKENS {
            let mut logits = vec![0.0_f32; cfg.vocab_size];
            decode_step(&model, tok, &mut static_state, &mut logits)?;
            static_outs.push(logits);
        }

        let (pool_eager, res_eager) =
            build_populated_multichunk_pool(&model, MULTICHUNK_SLOTS_PER_CHUNK_TARGET)?;
        assert!(pool_eager.num_chunks() >= MULTICHUNK_MIN_CHUNKS);
        let mut eager_state = SessionState::for_model(&model)
            .with_slot_pool(pool_eager)
            .with_residency(res_eager);
        eager_state.is_fully_resident = true;
        let mut eager_outs = Vec::with_capacity(MULTICHUNK_TOKENS.len());
        for tok in MULTICHUNK_TOKENS {
            let mut logits = vec![0.0_f32; cfg.vocab_size];
            decode_step(&model, tok, &mut eager_state, &mut logits)?;
            eager_outs.push(logits);
        }

        let (pool_replay, res_replay) =
            build_populated_multichunk_pool(&model, MULTICHUNK_SLOTS_PER_CHUNK_TARGET)?;
        assert!(pool_replay.num_chunks() >= MULTICHUNK_MIN_CHUNKS);
        set_decode_replay_enabled(true);
        reset_decode_replay_cache();
        reset_decode_replay_invalidations_total();
        let mut replay_state = SessionState::for_model(&model)
            .with_slot_pool(pool_replay)
            .with_residency(res_replay);
        replay_state.is_fully_resident = true;
        let mut recs = Vec::with_capacity(MULTICHUNK_TOKENS.len());
        for ((tok, eager_ref), static_ref) in MULTICHUNK_TOKENS
            .into_iter()
            .zip(&eager_outs)
            .zip(&static_outs)
        {
            let mut logits = vec![0.0_f32; cfg.vocab_size];
            decode_step(&model, tok, &mut replay_state, &mut logits)?;
            assert_eq!(submissions_last_step(), 1);
            recs.push(dispatches_recorded_last_step());
            assert!(max_abs_diff(&logits, eager_ref) <= BIT_EXACT_TOL);
            assert!(max_abs_diff(&logits, static_ref) <= TIGHT_GPU_TOL);
        }
        assert_single_capture_then_zero_dispatches(&recs, "MultiChunkSlotPool");
        assert_eq!(decode_replay_invalidations_total(), 0);

        let (alt_pool, alt_res) =
            build_populated_multichunk_pool(&model, MULTICHUNK_ALT_SLOTS_PER_CHUNK)?;
        assert!(alt_pool.num_chunks() >= MULTICHUNK_ALT_MIN_CHUNKS);
        let mut alt_state = SessionState::for_model(&model)
            .with_slot_pool(alt_pool)
            .with_residency(alt_res);
        alt_state.is_fully_resident = true;
        let mut alt_logits = vec![0.0_f32; cfg.vocab_size];
        decode_step(
            &model,
            MULTICHUNK_TOKENS[0],
            &mut alt_state,
            &mut alt_logits,
        )?;
        assert_eq!(decode_replay_invalidations_total(), 1);
        assert!(dispatches_recorded_last_step() > 0);
        if let Some(first_static) = static_outs.first() {
            assert!(max_abs_diff(&alt_logits, first_static) <= TIGHT_GPU_TOL);
        }
        Ok(())
    })
}

fn run_stochastic_sequence(
    model: &Model,
    replay: bool,
    temp: f32,
    seed: u64,
) -> Result<(Vec<u32>, Vec<usize>)> {
    set_decode_replay_enabled(replay);
    let opts = SamplingOptions {
        temperature: temp,
        top_k: Some(STOCH_TOP_K),
        top_p: Some(STOCH_TOP_P),
        seed: Some(seed),
        ..SamplingOptions::default()
    };
    let vocab = model.config.vocab_size;
    let mut state = SessionState::for_model(model);
    let mut prefill_logits = vec![0.0_f32; vocab];
    flm_engine::prefill(
        model,
        &STOCH_PREFILL_TOKENS,
        &mut state,
        None,
        &mut prefill_logits,
    )?;
    state.ensure_gpu_state(model)?;
    state.set_cpu_logits_required(false);
    state.set_debug_introspect_logits(false);
    state.set_sampling_options(opts);
    state.set_greedy_decode(true);
    if replay {
        reset_decode_replay_cache();
        reset_decode_replay_invalidations_total();
    }

    let mut cur_tok = STOCH_FIRST_DECODE_TOK;
    let mut sampled_seq = Vec::with_capacity(STOCH_STEPS);
    let mut recs = Vec::with_capacity(STOCH_STEPS);
    for step in 0..STOCH_STEPS {
        let mut logits = vec![0.0_f32; vocab];
        decode_step(model, cur_tok, &mut state, &mut logits)?;
        assert_eq!(submissions_last_step(), 1);
        recs.push(dispatches_recorded_last_step());
        let gpu_tok = state
            .last_sampled_token
            .ok_or_else(|| Error::Compute(format!("missing last_sampled_token at step {step}")))?;
        let adopted = state.sample_token_step_with_workspace(
            &mut logits,
            &state.token_history,
            &opts,
            None,
            None,
        )?;
        assert_eq!(gpu_tok, adopted);
        state.token_history.push(gpu_tok);
        sampled_seq.push(gpu_tok);
        cur_tok = gpu_tok;
    }
    Ok((sampled_seq, recs))
}

/// Verifies seeded stochastic GPU sampling (`temperature > 0`, `top_k`, `top_p`) replays with
/// zero recorded dispatches and produces identical token sequences to non-replay eager GPU decode.
#[test]
fn test_l180c_replay_stochastic_gpu_sampling_seeded_parity() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let cfg = ModelConfig::from_json_str(GQA_HYBRID_JSON).map_err(err_msg)?;
        let model = build_seeded_random_model(ctx, &cfg, SEED_STOCH);

        let (eager_alpha, _) =
            run_stochastic_sequence(&model, false, STOCH_TEMP, STOCH_SEED_ALPHA)?;
        let (replay_alpha, recs_alpha) =
            run_stochastic_sequence(&model, true, STOCH_TEMP, STOCH_SEED_ALPHA)?;
        assert_eq!(replay_alpha, eager_alpha);
        assert_single_capture_then_zero_dispatches(&recs_alpha, "stochastic alpha");

        let mut distinct = replay_alpha.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(distinct.len() >= STOCH_MIN_DISTINCT);

        let (greedy_seq, _) = run_stochastic_sequence(&model, false, 0.0, STOCH_SEED_ALPHA)?;
        assert_ne!(replay_alpha, greedy_seq);

        let (eager_beta, _) = run_stochastic_sequence(&model, false, STOCH_TEMP, STOCH_SEED_BETA)?;
        let (replay_beta, recs_beta) =
            run_stochastic_sequence(&model, true, STOCH_TEMP, STOCH_SEED_BETA)?;
        assert_eq!(replay_beta, eager_beta);
        assert_single_capture_then_zero_dispatches(&recs_beta, "stochastic beta");
        assert_ne!(replay_alpha, replay_beta);

        let (eager_hot, _) =
            run_stochastic_sequence(&model, false, STOCH_ALT_TEMP, STOCH_SEED_ALPHA)?;
        let (replay_hot, recs_hot) =
            run_stochastic_sequence(&model, true, STOCH_ALT_TEMP, STOCH_SEED_ALPHA)?;
        assert_eq!(replay_hot, eager_hot);
        assert_single_capture_then_zero_dispatches(&recs_hot, "stochastic alt temp");
        Ok(())
    })
}

fn configure_gqa_precision(state: &mut SessionState, precision: GqaKvPrecision) {
    for ls in &mut state.model_state.layers {
        if let LayerState::Gqa(cache) = ls {
            *cache = GqaKvCache::with_precision(cache.kv_heads, cache.raw_head_dim(), precision);
        }
    }
}

/// Verifies compressed GQA KV caches (`Bf16`, `Fp8E4m3`, `Q4_0`) hit secondary replay with zero
/// host dispatches, bit-exact parity vs eager GPU, and close parity vs native CPU compressed KV.
#[test]
fn test_l180c_replay_compressed_gqa_kv_bf16_fp8_q4_0_parity() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        for (json, seed_delta) in [(GQA_HYBRID_JSON, 0_u64), (GQA_PURE_JSON, 1_u64)] {
            let cfg = ModelConfig::from_json_str(json).map_err(err_msg)?;
            let model = build_seeded_random_model(
                Arc::clone(&ctx),
                &cfg,
                SEED_GQA_KV.wrapping_add(seed_delta),
            );
            for precision in [
                GqaKvPrecision::Bf16,
                GqaKvPrecision::Fp8E4m3,
                GqaKvPrecision::Q4_0,
            ] {
                verify_single_compressed_gqa(&model, precision)?;
            }
        }
        Ok(())
    })
}

fn verify_single_compressed_gqa(model: &Model, precision: GqaKvPrecision) -> Result<()> {
    let vocab = model.config.vocab_size;
    let mut cpu_st = SessionState::for_model(model);
    configure_gqa_precision(&mut cpu_st, precision);
    let mut cpu_outs = Vec::with_capacity(GQA_KV_TOKENS.len());
    for tok in GQA_KV_TOKENS {
        let mut logits = vec![0.0_f32; vocab];
        flm_engine::decode_step_native(model, tok, &mut cpu_st, &mut logits)?;
        cpu_outs.push(logits);
    }

    let run = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut st = SessionState::for_model(model);
        configure_gqa_precision(&mut st, precision);
        let mut outs = Vec::with_capacity(GQA_KV_TOKENS.len());
        let mut recs = Vec::with_capacity(GQA_KV_TOKENS.len());
        for tok in GQA_KV_TOKENS {
            let mut logits = vec![0.0_f32; vocab];
            decode_step(model, tok, &mut st, &mut logits)?;
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            recs.push(dispatches_recorded_last_step());
        }
        Ok((outs, recs))
    };
    let (eager, _) = run(false)?;
    let (replayed, recs) = run(true)?;
    assert_single_capture_then_zero_dispatches(&recs, "compressed GQA KV");
    for ((got, want), cpu_ref) in replayed.iter().zip(&eager).zip(&cpu_outs) {
        assert!(max_abs_diff(got, want) <= BIT_EXACT_TOL);
        assert!(max_abs_diff(got, cpu_ref) <= COMPRESSED_KV_CPU_PARITY_TOL);
    }
    Ok(())
}

fn verify_dsa_model_replay(json: &str, seed: u64) -> Result<()> {
    let ctx = vulkan_ctx()?;
    let cfg = ModelConfig::from_json_str(json).map_err(err_msg)?;
    let mut model = build_seeded_random_model(ctx, &cfg, seed);
    let mut attached = 0_u64;
    for layer in &mut model.layers {
        if let AttentionModule::Mla(ref mut mla) = layer.attention {
            attached += 1;
            mla.dsa_indexer = Some(build_seeded_dsa_indexer(
                mla.hidden_size,
                mla.q_a_layernorm.dim,
                seed.wrapping_add(attached * 0x100),
            ));
        }
    }
    assert!(attached >= 1);

    let run = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut st = SessionState::for_model(&model);
        let mut outs = Vec::with_capacity(DSA_TOKENS.len());
        let mut recs = Vec::with_capacity(DSA_TOKENS.len());
        for (step_idx, tok) in DSA_TOKENS.into_iter().enumerate() {
            let mut logits = vec![0.0_f32; cfg.vocab_size];
            decode_step(&model, tok, &mut st, &mut logits)?;
            if replay && step_idx == 0 {
                reset_decode_replay_invalidations_total();
            }
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            recs.push(dispatches_recorded_last_step());
        }
        Ok((outs, recs))
    };
    let (eager, _) = run(false)?;
    let (replayed, recs) = run(true)?;
    assert_single_capture_then_zero_dispatches(&recs, "DSA MLA decode");
    assert_eq!(decode_replay_invalidations_total(), 0);
    for (got, want) in replayed.iter().zip(&eager) {
        assert!(max_abs_diff(got, want) <= BIT_EXACT_TOL);
    }
    Ok(())
}

/// Verifies DSA (`DsaLightningIndexer`) secondary replay across `seq_len = 1..=7` (`index_topk = 3`)
/// for both custom-dimension `ID_MLA_DECODE_DSA` and standard-dimension `ID_MLA_DECODE_DSA_Q4`.
#[test]
fn test_l180c_replay_dsa_layers_dense_and_q4_parity() -> Result<()> {
    with_replay_lock(|| {
        verify_dsa_model_replay(CUSTOM_MLA_JSON, SEED_DSA_CUSTOM)?;
        verify_dsa_model_replay(STD_MLA_JSON, SEED_DSA_STD)
    })
}

fn seed_gqa_ring_state(
    state: &mut SessionState,
    ctx: Option<&dyn ComputeDevice>,
    precision: GqaKvPrecision,
    window: usize,
    pre_tokens: usize,
) -> Result<()> {
    for ls in &mut state.model_state.layers {
        let LayerState::Gqa(cache) = ls else {
            continue;
        };
        let kv_heads = cache.kv_heads;
        let head_dim = cache.raw_head_dim();
        let kv_dim = kv_heads * head_dim;
        let mut ring =
            GqaKvCache::with_precision(kv_heads, head_dim, precision).with_layout(KvLayout::Ring {
                window,
                ubatch_slack: 0,
            });
        let k_all = seeded_vec(SEED_CACHE_K, pre_tokens * kv_dim, 0.35);
        let v_all = seeded_vec(SEED_CACHE_V, pre_tokens * kv_dim, 0.35);
        for (kr, vr) in k_all.chunks_exact(kv_dim).zip(v_all.chunks_exact(kv_dim)) {
            ring.push(kr, vr);
        }
        if let Some(dev) = ctx {
            ring.allocate_device(dev, window)?;
        }
        *cache = ring;
    }
    state.step = pre_tokens;
    Ok(())
}

fn verify_gqa_ring_wrap_case(
    model: &Model,
    precision: GqaKvPrecision,
    pre_tokens: usize,
    cpu_tol: Option<f32>,
) -> Result<()> {
    let vocab = model.config.vocab_size;
    let cpu_outs = if cpu_tol.is_some() {
        let mut cpu_st = SessionState::for_model(model);
        seed_gqa_ring_state(&mut cpu_st, None, precision, RING_GQA_WINDOW, pre_tokens)?;
        let mut outs = Vec::with_capacity(RING_GQA_WRAP_STEPS.len());
        for tok in RING_GQA_WRAP_STEPS {
            let mut logits = vec![0.0_f32; vocab];
            flm_engine::decode_step_native(model, tok, &mut cpu_st, &mut logits)?;
            outs.push(logits);
        }
        Some(outs)
    } else {
        None
    };

    let run = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut st = SessionState::for_model(model);
        seed_gqa_ring_state(
            &mut st,
            Some(model.context.as_ref()),
            precision,
            RING_GQA_WINDOW,
            pre_tokens,
        )?;
        let mut outs = Vec::with_capacity(RING_GQA_WRAP_STEPS.len());
        let mut recs = Vec::with_capacity(RING_GQA_WRAP_STEPS.len());
        for (step_idx, tok) in RING_GQA_WRAP_STEPS.into_iter().enumerate() {
            let mut logits = vec![0.0_f32; vocab];
            decode_step(model, tok, &mut st, &mut logits)?;
            if replay && step_idx == 0 {
                reset_decode_replay_invalidations_total();
            }
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            recs.push(dispatches_recorded_last_step());
        }
        Ok((outs, recs))
    };

    let (eager, _) = run(false)?;
    let (replayed, recs) = run(true)?;
    assert_single_capture_then_zero_dispatches(&recs, "KvLayout::Ring GQA wraparound");
    assert_eq!(decode_replay_invalidations_total(), 0);
    for (idx, (got, want)) in replayed.iter().zip(&eager).enumerate() {
        let gpu_diff = max_abs_diff(got, want);
        assert!(
            gpu_diff <= BIT_EXACT_TOL,
            "ring GQA {precision:?} GPU mismatch at pos={}: diff={gpu_diff}",
            pre_tokens + idx
        );
        if let (Some(tol), Some(cpu_ref)) = (cpu_tol, cpu_outs.as_ref().and_then(|v| v.get(idx))) {
            let cpu_diff = max_abs_diff(got, cpu_ref);
            assert!(
                cpu_diff <= tol,
                "ring GQA {precision:?} CPU mismatch at pos={}: diff={cpu_diff} > {tol}",
                pre_tokens + idx
            );
        }
    }
    Ok(())
}

/// Verifies `KvLayout::Ring` sliding-window wraparound (`steps > window = 256` on the `>= 256`
/// Split-K path, captured both before and after wrap, plus unfused `scatter_rows_ring`) replays
/// with zero host dispatches and matches eager GPU and CPU across `F32`, `Bf16`, `Fp8E4m3`, `Q4_0`.
#[test]
fn test_l180c_replay_gqa_ring_wraparound_f32_bf16_fp8_q4_0_and_splitk() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let cfg = ModelConfig::from_json_str(GQA_RING_JSON).map_err(err_msg)?;
        let mut model = build_seeded_random_model(Arc::clone(&ctx), &cfg, SEED_RING_GQA);
        for layer in &mut model.layers {
            if let AttentionModule::Gqa(ref mut gqa) = layer.attention {
                gqa.sliding_window = RING_GQA_WINDOW;
            }
        }
        for (precision, cpu_tol) in [
            (GqaKvPrecision::F32, F32_RING_CPU_PARITY_TOL),
            (GqaKvPrecision::Bf16, COMPRESSED_KV_CPU_PARITY_TOL),
            (GqaKvPrecision::Fp8E4m3, COMPRESSED_KV_CPU_PARITY_TOL),
            (GqaKvPrecision::Q4_0, COMPRESSED_KV_CPU_PARITY_TOL),
        ] {
            verify_gqa_ring_wrap_case(&model, precision, RING_GQA_PRE_TOKENS, Some(cpu_tol))?;
            verify_gqa_ring_wrap_case(&model, precision, RING_GQA_POST_WRAP_PRE, Some(cpu_tol))?;
        }

        let mut unfused = build_seeded_random_model(ctx, &cfg, SEED_RING_GQA ^ 0x55);
        for layer in &mut unfused.layers {
            if let AttentionModule::Gqa(ref mut gqa) = layer.attention {
                gqa.sliding_window = RING_GQA_WINDOW;
                gqa.v_norm_eps = Some(RING_GQA_VNORM_EPS);
            }
        }
        for precision in [GqaKvPrecision::F32, GqaKvPrecision::Bf16] {
            verify_gqa_ring_wrap_case(&unfused, precision, RING_GQA_PRE_TOKENS, None)?;
            verify_gqa_ring_wrap_case(&unfused, precision, RING_GQA_POST_WRAP_PRE, None)?;
        }
        Ok(())
    })
}

fn seed_mla_layer_with_precision(
    state: &mut SessionState,
    ctx: &dyn ComputeDevice,
    precision: KvPrecision,
    pre_tokens: usize,
    alloc_cap: usize,
    dsa_key_dim: Option<usize>,
) -> Result<()> {
    let lat = seeded_vec(SEED_CACHE_LAT, pre_tokens * MLA_STD_KV_RANK, 0.25);
    let pe = seeded_vec(SEED_CACHE_PE, pre_tokens * MLA_STD_ROPE_DIM, 0.25);
    for ls in &mut state.model_state.layers {
        let LayerState::Mla(cache) = ls else {
            continue;
        };
        cache.set_precision(precision);
        for (lat_row, pe_row) in lat
            .as_chunks::<MLA_STD_KV_RANK>()
            .0
            .iter()
            .zip(pe.as_chunks::<MLA_STD_ROPE_DIM>().0.iter())
        {
            cache.push(lat_row, pe_row);
        }
        if let Some(k_dim) = dsa_key_dim {
            let mut idx_cache = IndexerKvCache::new(k_dim, precision);
            let k_all = seeded_vec(SEED_CACHE_IDX_K, pre_tokens * k_dim, 0.25);
            for row in k_all.chunks_exact(k_dim) {
                idx_cache.push(row);
            }
            cache.set_indexer_cache(Some(idx_cache));
        }
        cache.allocate_device(ctx, alloc_cap)?;
    }
    state.step = pre_tokens;
    Ok(())
}

/// Verifies `KvPrecision::Bf16` and `KvPrecision::Fp8E4m3` MLA layers hit secondary replay across
/// both dynamic Split-K (`seq_len = 256..=260`) and DSA (`seq_len = 1..=7`) without bailout.
#[test]
fn test_l180c_replay_mla_bf16_fp8_splitk_and_dsa_parity() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let cfg = ModelConfig::from_json_str(STD_MLA_JSON).map_err(err_msg)?;
        let splitk_model = build_seeded_random_model(Arc::clone(&ctx), &cfg, SEED_MLA_PREC);
        let mut dsa_model = build_seeded_random_model(ctx, &cfg, SEED_MLA_PREC ^ 0x33);
        for layer in &mut dsa_model.layers {
            if let AttentionModule::Mla(ref mut mla) = layer.attention {
                mla.dsa_indexer = Some(build_seeded_dsa_indexer(
                    mla.hidden_size,
                    mla.q_a_layernorm.dim,
                    SEED_MLA_PREC ^ 0x44,
                ));
            }
        }

        for precision in [KvPrecision::Bf16, KvPrecision::Fp8E4m3] {
            let run_sk = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
                set_decode_replay_enabled(replay);
                if replay {
                    reset_decode_replay_cache();
                    reset_decode_replay_invalidations_total();
                }
                let mut st = SessionState::for_model(&splitk_model);
                seed_mla_layer_with_precision(
                    &mut st,
                    splitk_model.context.as_ref(),
                    precision,
                    SPLITK_BOUNDARY_1_PRE,
                    SPLITK_CAP,
                    None,
                )?;
                let mut outs = Vec::with_capacity(SPLITK_BOUNDARY_1_STEPS.len());
                let mut recs = Vec::with_capacity(SPLITK_BOUNDARY_1_STEPS.len());
                for tok in SPLITK_BOUNDARY_1_STEPS {
                    let mut logits = vec![0.0_f32; cfg.vocab_size];
                    decode_step(&splitk_model, tok, &mut st, &mut logits)?;
                    assert_eq!(submissions_last_step(), 1);
                    outs.push(logits);
                    recs.push(dispatches_recorded_last_step());
                }
                Ok((outs, recs))
            };
            let (eager_sk, _) = run_sk(false)?;
            let (replay_sk, recs_sk) = run_sk(true)?;
            assert_single_capture_then_zero_dispatches(&recs_sk, "MLA Bf16/Fp8 Split-K");
            assert_eq!(decode_replay_invalidations_total(), 0);
            for (got, want) in replay_sk.iter().zip(&eager_sk) {
                assert!(max_abs_diff(got, want) <= MLA_FP8_GPU_PARITY_TOL);
            }

            let run_dsa = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
                set_decode_replay_enabled(replay);
                if replay {
                    reset_decode_replay_cache();
                    reset_decode_replay_invalidations_total();
                }
                let mut st = SessionState::for_model(&dsa_model);
                for ls in &mut st.model_state.layers {
                    if let LayerState::Mla(cache) = ls {
                        cache.set_precision(precision);
                    }
                }
                let mut outs = Vec::with_capacity(DSA_TOKENS.len());
                let mut recs = Vec::with_capacity(DSA_TOKENS.len());
                for tok in DSA_TOKENS {
                    let mut logits = vec![0.0_f32; cfg.vocab_size];
                    decode_step(&dsa_model, tok, &mut st, &mut logits)?;
                    assert_eq!(submissions_last_step(), 1);
                    outs.push(logits);
                    recs.push(dispatches_recorded_last_step());
                }
                Ok((outs, recs))
            };
            let (eager_dsa, _) = run_dsa(false)?;
            let (replay_dsa, recs_dsa) = run_dsa(true)?;
            assert_single_capture_then_zero_dispatches(&recs_dsa, "MLA Bf16/Fp8 DSA");
            assert_eq!(decode_replay_invalidations_total(), 0);
            for (got, want) in replay_dsa.iter().zip(&eager_dsa) {
                assert!(max_abs_diff(got, want) <= BIT_EXACT_TOL);
            }
        }
        Ok(())
    })
}

fn build_hybrid_swa_mla_model(
    ctx: &Arc<dyn ComputeDevice>,
    with_dsa: bool,
    seed: u64,
) -> Result<Model> {
    let mla_cfg = ModelConfig::from_json_str(HYBRID_MLA_BASE_JSON).map_err(err_msg)?;
    let gqa_cfg = ModelConfig::from_json_str(GQA_RING_JSON).map_err(err_msg)?;
    let mut hybrid = build_seeded_random_model(Arc::clone(ctx), &mla_cfg, seed);
    let mut gqa_donor = build_seeded_random_model(Arc::clone(ctx), &gqa_cfg, seed ^ 0xA5);
    let donor_attn = gqa_donor
        .layers
        .pop()
        .ok_or_else(|| Error::InvalidShape("missing donor GQA layer".to_owned()))?
        .attention;
    let AttentionModule::Gqa(mut swa_gqa) = donor_attn else {
        return Err(Error::InvalidShape(
            "expected donor GQA attention".to_owned(),
        ));
    };
    swa_gqa.sliding_window = HYBRID_SWA_WINDOW;
    if let Some(first) = hybrid.layers.first_mut() {
        first.attention = AttentionModule::Gqa(swa_gqa);
    }
    if let Some(plan0) = hybrid.plans.first_mut() {
        plan0.attention = AttentionKind::Gqa;
    }
    if with_dsa
        && let Some(second) = hybrid.layers.get_mut(1)
        && let AttentionModule::Mla(ref mut mla) = second.attention
    {
        let mut idx = build_seeded_dsa_indexer(mla.hidden_size, mla.q_a_layernorm.dim, seed ^ 0x5A);
        idx.spec.index_topk = HYBRID_DSA_TOPK;
        mla.dsa_indexer = Some(idx);
    }
    Ok(hybrid)
}

fn verify_hybrid_growth_sequence(
    model: &Model,
    precision: KvPrecision,
    (pre_tokens, init_mla_cap): (usize, usize),
    dsa_key_dim: Option<usize>,
    tol: f32,
) -> Result<()> {
    let vocab = model.config.vocab_size;
    let run = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>, u64)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut st = SessionState::for_model(model);
        seed_gqa_ring_state(
            &mut st,
            Some(model.context.as_ref()),
            GqaKvPrecision::from(precision),
            HYBRID_SWA_WINDOW,
            pre_tokens,
        )?;
        seed_mla_layer_with_precision(
            &mut st,
            model.context.as_ref(),
            precision,
            pre_tokens,
            init_mla_cap,
            dsa_key_dim,
        )?;
        let mut outs = Vec::with_capacity(HYBRID_WRAP_STEPS.len());
        let mut recs = Vec::with_capacity(HYBRID_WRAP_STEPS.len());
        for (step_idx, tok) in HYBRID_WRAP_STEPS.into_iter().enumerate() {
            let mut logits = vec![0.0_f32; vocab];
            decode_step(model, tok, &mut st, &mut logits)?;
            if replay && step_idx == 0 {
                reset_decode_replay_invalidations_total();
            }
            assert_eq!(submissions_last_step(), 1);
            outs.push(logits);
            recs.push(dispatches_recorded_last_step());
        }
        Ok((outs, recs, decode_replay_invalidations_total()))
    };

    let (eager, _, _) = run(false)?;
    let (replayed, recs, inv_total) = run(true)?;
    let growth_step = init_mla_cap.saturating_sub(pre_tokens);
    for (step, &rec) in recs.iter().enumerate() {
        if step == 0 || step == growth_step {
            assert!(
                rec > 0,
                "hybrid SWA+MLA expected capture at step {step}, got {recs:?}"
            );
        } else {
            assert_eq!(
                rec, 0,
                "hybrid SWA+MLA expected 0-dispatch replay at step {step}, got {recs:?}"
            );
        }
    }
    let expected_inv = u64::from(growth_step < HYBRID_WRAP_STEPS.len());
    assert_eq!(
        inv_total, expected_inv,
        "hybrid SWA+MLA invalidation count mismatch for pre={pre_tokens}, cap={init_mla_cap}"
    );
    for (step, (got, want)) in replayed.iter().zip(&eager).enumerate() {
        let diff = max_abs_diff(got, want);
        assert!(
            diff <= tol,
            "hybrid SWA+MLA {precision:?} mismatch at seq_len={}: diff={diff} > {tol}",
            pre_tokens + step + 1
        );
    }
    Ok(())
}

/// Verifies hybrid SWA `KvLayout::Ring` (`window = 16`) + Split-K and DSA MLA models size
/// `splitk_cap`/`dsa_cap` by per-kind `.max()` across `seq_len > 16`, `> 256`, and `512 -> 513`,
/// and fire `CapacityGrowth` exactly once when non-ring MLA layers grow alongside a fixed ring.
#[test]
fn test_l180c_replay_hybrid_swa_ring_plus_splitk_and_dsa_mla_growth() -> Result<()> {
    with_replay_lock(|| {
        let ctx = vulkan_ctx()?;
        let splitk_hybrid = build_hybrid_swa_mla_model(&ctx, false, SEED_HYBRID_SWA_MLA)?;
        let dsa_hybrid = build_hybrid_swa_mla_model(&ctx, true, SEED_HYBRID_SWA_MLA ^ 0x77)?;
        let dsa_k_dim = DSA_INDEX_HEAD_DIM as usize;

        for precision in [KvPrecision::Bf16, KvPrecision::Fp8E4m3] {
            verify_hybrid_growth_sequence(
                &splitk_hybrid,
                precision,
                (SPLITK_BOUNDARY_1_PRE, HYBRID_GROWTH_INIT_CAP),
                None,
                MLA_FP8_GPU_PARITY_TOL,
            )?;
            verify_hybrid_growth_sequence(
                &splitk_hybrid,
                precision,
                (SPLITK_BOUNDARY_2_PRE, SPLITK_CAP),
                None,
                MLA_FP8_GPU_PARITY_TOL,
            )?;
        }
        for precision in [KvPrecision::F32, KvPrecision::Bf16, KvPrecision::Fp8E4m3] {
            verify_hybrid_growth_sequence(
                &dsa_hybrid,
                precision,
                (HYBRID_SHORT_PRE, HYBRID_SHORT_INIT_CAP),
                Some(dsa_k_dim),
                MLA_FP8_GPU_PARITY_TOL,
            )?;
            verify_hybrid_growth_sequence(
                &dsa_hybrid,
                precision,
                (SPLITK_BOUNDARY_1_PRE, HYBRID_GROWTH_INIT_CAP),
                Some(dsa_k_dim),
                MLA_FP8_GPU_PARITY_TOL,
            )?;
        }
        Ok(())
    })
}
