// verification-level: V5
//! Engine-level GPU prefill + decode parity suite for `L172.B.2`:
//! 1. `gpu_batched_mla` + `MlaAttention::prefill_dsa_indexer_keys_gpu` multi-token GPU prefill
//!    (`M = 12`, `index_topk = 4`) -> $O(1)$ `DecodeStateMachine` GPU decode parity.
//! 2. `try_execute_chunk_kda_batch_gpu` + `KdaAttention::forward_batch_gpu_buf` pure-GPU prefill
//!    (`head_dim = 128` WY + active KDA `LoRA` + `MoE` layer with `LoRA`, `0` host `qmm` bounce)
//!    -> `DecodeStateMachine` GPU decode parity.
//! 3. `> 128` experts (`160` experts, `hidden = 128 < 256`) `router_gate_lora` split-router parity
//!    and ordered two-phase `record_layer_missing_routed_moe_finish_ordered` routed-expert `LoRA`.
#![cfg(test)]

use std::sync::{Arc, Mutex, OnceLock};

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_engine::{
    DecodeStateMachine, SessionState,
    prefill::{
        batched_mla_blocks_total, kda_batch_gpu_buf_calls_total, prefill, prefill_host_syncs_total,
        reset_batched_mla_blocks_total, reset_kda_batch_gpu_buf_calls_total,
        reset_prefill_host_syncs_total,
    },
    state_machine::DecodeStep,
};
use flm_model::{
    ModelConfig,
    constants::{
        KDA_CONV_KERNEL_SIZE, KDA_HEAD_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, LayerState, MlpModule, Model,
        graph_weights::{ExpertResidency, GraphWeights},
        record::OrderedMissingRoutedMoeArgs,
    },
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        lora::{LoraDelta, PagedExpertLoraBank},
        mla::{
            DsaLightningIndexer, DsaSpec, IndexerKvCache, MlaAttention, MlaProjections,
            record::{dsa_indexer_key_copy_count, reset_dsa_indexer_key_copy_count},
        },
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_testkit::{
    gpu,
    rng::{bf16_exact_signed, next_u32},
    tolerance::{TOL_CPU_GPU_F32, TOL_MLX_FORWARD_LOGITS, assert_rel_l2},
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

const COMPACT_HIDDEN: usize = 256;
const SMALL_HIDDEN: usize = 128;
const COMPACT_VOCAB: usize = 256;
const COMPACT_VOCAB_U32: u32 = 256;
const COMPACT_DENSE_INTER: usize = 128;
const COMPACT_MOE_INTER: usize = 128;
const COMPACT_SHARED_INTER: usize = 128;
const COMPACT_NUM_EXPERTS: usize = 16;
const LARGE_EXPERTS: usize = 160;
const COMPACT_LORA_RANK: usize = 8;
const COMPACT_LORA_SCALE: f32 = 2.0;
const ROUTER_GATE_SCALE: f32 = 4.0;
const TEST_MAX_SEQ_LEN: usize = 128;
const TEST_ARENA_WORDS: usize = 512 * 1024;
const RESIDENT_SPLIT_COUNT: usize = 4;
const MISSING_SPLIT_COUNT: usize = 4;
const IDENTITY_PERM_8: u64 = 0x7654_3210;

const MLA_TEST_HEADS: usize = 4;
const MLA_Q_LORA_RANK: usize = 64;
const MLA_KV_LORA_RANK: usize = 64;
const MLA_QK_NOPE_DIM: usize = 64;
const MLA_QK_ROPE_DIM: usize = 64;
const MLA_QK_HEAD_DIM: usize = MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM;
const MLA_V_HEAD_DIM: usize = 64;
const MLA_ROPE_THETA: f64 = 10_000.0;
const DSA_TEST_HEADS: u32 = 4;
const DSA_TEST_HEAD_DIM: u32 = 64;
const DSA_TEST_TOPK: u32 = 4;
const DSA_PREFILL_LEN_U32: u32 = 12;
const DSA_DECODE_STEPS_U32: u32 = 5;
const KDA_WY_PREFILL_LEN_U32: u32 = 16;

const RMS_NORM_EPS: f32 = 1.0e-6;
const AMP_EMBED: f32 = 1.0 / 16.0;
const AMP_PROJ: f32 = 1.0 / 512.0;
const AMP_HEAD: f32 = 1.0 / 64.0;
const AMP_LORA: f32 = 0.25;
const GPU_REF_MAX_ABS_TOL: f32 = 1.0e-3;
const MIN_LORA_DIFF: f32 = 1.0e-2;

const TARGET_KDA_Q: &str = "model.layers.0.attention.q_proj";
const TARGET_KDA_O: &str = "model.layers.0.attention.o_proj";
const TARGET_SHARED_GATE: &str = "model.layers.0.mlp.shared_experts.gate_proj";
const TARGET_SHARED_DOWN: &str = "model.layers.0.mlp.shared_experts.down_proj";
const TARGET_ROUTER_GATE: &str = "model.layers.0.mlp.gate.weight";

const ENGINE_TEST_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 256,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "head_dim": 64,
  "vocab_size": 256,
  "max_position_embeddings": 128,
  "num_experts": 16,
  "num_experts_per_tok": 8,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 2.5,
  "first_k_dense_replace": 0,
  "layer_group_size": 1,
  "q_lora_rank": 64,
  "kv_lora_rank": 64,
  "qk_head_dim": 128,
  "qk_nope_head_dim": 64,
  "qk_rope_head_dim": 64,
  "rotary_dim": 64,
  "v_head_dim": 64,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

fn compute_err(err: impl std::fmt::Display) -> flm_common::Error {
    flm_common::Error::Compute(err.to_string())
}

fn with_test_lock<R>(f: impl FnOnce() -> R) -> R {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = match LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let out = f();
    drop(guard);
    out
}

type VulkanSetup = (Arc<dyn ComputeDevice>, Arc<KernelRegistry>);

fn setup_vulkan() -> flm_common::Result<Option<VulkanSetup>> {
    static SHARED: OnceLock<Result<Option<VulkanSetup>, String>> = OnceLock::new();
    let cached = SHARED.get_or_init(|| {
        let ctx = match Context::new() {
            Ok(c) => Arc::new(c),
            Err(err) => {
                assert!(
                    !gpu::require_gpu_env(),
                    "Vulkan context creation failed while {} is set: {err}",
                    gpu::ENV_REQUIRE_GPU
                );
                gpu::warn_no_gpu();
                return Ok(None);
            }
        };
        let device: Arc<dyn ComputeDevice> = ctx;
        let registry = KernelRegistry::new(Arc::clone(&device)).map_err(|e| e.to_string())?;
        Ok(Some((device, Arc::new(registry))))
    });
    match cached {
        Ok(Some((d, r))) => Ok(Some((Arc::clone(d), Arc::clone(r)))),
        Ok(None) => Ok(None),
        Err(msg) => Err(flm_common::Error::Compute(msg.clone())),
    }
}

fn seeded_quant(in_features: usize, out_features: usize, seed: u64, amp: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_features.saturating_mul(in_features.div_euclid(NIBBLES_PER_U32));
    let groups = out_features.saturating_mul(in_features.div_euclid(QUANT_GROUP_SIZE));
    let w_q: Vec<u32> = (0..words).map(|_i| next_u32(&mut rng)).collect();
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _ in 0..groups {
        scales.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amp)));
        biases.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amp)));
    }
    QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        w_q,
        scales,
        biases,
    )
}

fn seeded_f32_vec(len: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..len)
        .map(|_i| bf16_exact_signed(&mut rng, amp))
        .collect()
}

fn seeded_lora(
    target: &str,
    in_features: usize,
    out_features: usize,
    seed: u64,
) -> flm_common::Result<LoraDelta> {
    LoraDelta::new_with_scale(
        target,
        in_features,
        out_features,
        COMPACT_LORA_SCALE,
        seeded_f32_vec(COMPACT_LORA_RANK * in_features, seed, AMP_LORA),
        seeded_f32_vec(out_features * COMPACT_LORA_RANK, seed + 1, AMP_LORA),
    )
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn drive_sm_sync(sm: &mut DecodeStateMachine<'_>) -> flm_common::Result<()> {
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

fn build_single_layer_model(
    ctx: &Arc<dyn ComputeDevice>,
    hidden: usize,
    num_experts: usize,
    attention: AttentionModule,
    mlp: MlpModule,
) -> flm_common::Result<Model> {
    let attn_kind = match attention {
        AttentionModule::Gqa(_) => AttentionKind::Gqa,
        AttentionModule::Mla(_) => AttentionKind::Mla,
        AttentionModule::Kda(_) => AttentionKind::Kda,
        AttentionModule::Mamba2(_) => AttentionKind::Mamba2,
        AttentionModule::Rwkv7(_) => AttentionKind::Rwkv7,
    };
    let mlp_kind = match mlp {
        MlpModule::Dense(_) => MlpKind::Dense,
        MlpModule::Moe(_) => MlpKind::Moe,
    };
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: attn_kind,
        attn_cfg: CfgIdx::new(0),
        mlp: mlp_kind,
        mlp_cfg: CfgIdx::new(0),
    };
    let layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::new(hidden, RMS_NORM_EPS, seeded_f32_vec(hidden, 0x7001, 0.5)),
        post_self_attn_layernorm: None,
        attention,
        post_attention_layernorm: RmsNorm::new(
            hidden,
            RMS_NORM_EPS,
            seeded_f32_vec(hidden, 0x7002, 0.5),
        ),
        post_feedforward_layernorm: None,
        mlp,
        prerouter: None,
    };
    let mut cfg = ModelConfig::from_json_str(ENGINE_TEST_CONFIG_JSON)?;
    cfg.hidden_size = hidden;
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = COMPACT_VOCAB;
    cfg.num_experts = num_experts;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan],
        seeded_quant(hidden, COMPACT_VOCAB, 0x7101, AMP_EMBED),
        vec![layer],
        RmsNorm::new(hidden, RMS_NORM_EPS, seeded_f32_vec(hidden, 0x7003, 0.5)),
        seeded_quant(hidden, COMPACT_VOCAB, 0x7102, AMP_HEAD),
    ))
}

fn build_moe_with_loras(hidden: usize, num_experts: usize) -> flm_common::Result<MoeBlock> {
    let mut experts = Vec::with_capacity(num_experts);
    for expert_idx in 0..num_experts {
        let s = 0x5000_u64 + (expert_idx as u64) * 8;
        experts.push(ExpertBundle::new(
            expert_idx,
            seeded_quant(hidden, COMPACT_MOE_INTER, s, 1.0 / 16.0),
            seeded_quant(hidden, COMPACT_MOE_INTER, s + 1, 1.0 / 16.0),
            seeded_quant(COMPACT_MOE_INTER, hidden, s + 2, 1.0 / 16.0),
        ));
    }
    let mut moe = MoeBlock::new(
        seeded_f32_vec(num_experts * hidden, 0x5501, 0.05),
        seeded_f32_vec(num_experts, 0x5502, 0.02),
        seeded_quant(hidden, COMPACT_SHARED_INTER, 0x5601, AMP_PROJ),
        seeded_quant(hidden, COMPACT_SHARED_INTER, 0x5602, AMP_PROJ),
        seeded_quant(COMPACT_SHARED_INTER, hidden, 0x5603, AMP_PROJ),
        experts,
    )?;
    let make_shared_lora = |target: &str, in_f: usize, out_f: usize, seed: u64| LoraDelta {
        target: target.to_owned(),
        in_features: in_f,
        out_features: out_f,
        rank: COMPACT_LORA_RANK,
        scale: COMPACT_LORA_SCALE,
        lora_a: seeded_f32_vec(COMPACT_LORA_RANK * in_f, seed, AMP_LORA),
        lora_b: seeded_f32_vec(out_f * COMPACT_LORA_RANK, seed + 1, AMP_LORA),
    };
    moe.set_shared_loras(
        None,
        Some(make_shared_lora(
            TARGET_SHARED_GATE,
            hidden,
            COMPACT_SHARED_INTER,
            0x5701,
        )),
        Some(make_shared_lora(
            TARGET_SHARED_DOWN,
            COMPACT_SHARED_INTER,
            hidden,
            0x5703,
        )),
    );
    let mut bank = PagedExpertLoraBank::new_seeded(
        0,
        hidden,
        num_experts,
        moe.top_k,
        COMPACT_LORA_RANK,
        4.0,
        0x5801,
    )?;
    bank.router_gate_lora = LoraDelta::new_router_gate(
        TARGET_ROUTER_GATE,
        hidden,
        num_experts,
        ROUTER_GATE_SCALE,
        seeded_f32_vec(COMPACT_LORA_RANK * hidden, 0x5811, 0.8),
        seeded_f32_vec(num_experts * COMPACT_LORA_RANK, 0x5812, 0.8),
    )?;
    moe.set_paged_lora_bank(Some(bank));
    Ok(moe)
}

#[test]
fn test_engine_gpu_batched_mla_dsa_prefill_and_o1_decode_parity() -> flm_common::Result<()> {
    with_test_lock(|| {
        let Some((ctx, _registry)) = setup_vulkan()? else {
            return Ok(());
        };
        let spec = DsaSpec::new(DSA_TEST_HEADS, DSA_TEST_HEAD_DIM, DSA_TEST_TOPK);
        let indexer = DsaLightningIndexer::new(
            spec,
            seeded_quant(MLA_Q_LORA_RANK, spec.query_total_dim(), 0x3101, 0.08),
            seeded_quant(COMPACT_HIDDEN, spec.key_dim(), 0x3102, 0.08),
            RmsNorm::new(
                spec.key_dim(),
                RMS_NORM_EPS,
                seeded_f32_vec(spec.key_dim(), 0x3103, 0.7),
            ),
            seeded_quant(COMPACT_HIDDEN, DSA_TEST_HEADS as usize, 0x3104, 0.12),
            MLA_ROPE_THETA,
        );
        let mut mla = MlaAttention::new(
            MlaProjections {
                q_a_proj: seeded_quant(COMPACT_HIDDEN, MLA_Q_LORA_RANK, 0x3001, AMP_PROJ),
                q_a_layernorm: RmsNorm::new(
                    MLA_Q_LORA_RANK,
                    RMS_NORM_EPS,
                    seeded_f32_vec(MLA_Q_LORA_RANK, 0x3002, 0.6),
                ),
                q_b_proj: seeded_quant(
                    MLA_Q_LORA_RANK,
                    MLA_TEST_HEADS * MLA_QK_HEAD_DIM,
                    0x3003,
                    AMP_PROJ,
                ),
                kv_a_proj_with_mqa: seeded_quant(
                    COMPACT_HIDDEN,
                    MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM,
                    0x3004,
                    AMP_PROJ,
                ),
                kv_a_layernorm: RmsNorm::new(
                    MLA_KV_LORA_RANK,
                    RMS_NORM_EPS,
                    seeded_f32_vec(MLA_KV_LORA_RANK, 0x3005, 0.6),
                ),
                kv_b_proj: seeded_quant(
                    MLA_KV_LORA_RANK,
                    MLA_TEST_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                    0x3006,
                    AMP_PROJ,
                ),
                g_proj: None,
                dense: seeded_quant(
                    MLA_TEST_HEADS * MLA_V_HEAD_DIM,
                    COMPACT_HIDDEN,
                    0x3007,
                    AMP_PROJ,
                ),
            },
            MLA_ROPE_THETA,
        )?;
        mla.dsa_indexer = Some(indexer);
        let dense = DenseMlp::new(
            seeded_quant(COMPACT_HIDDEN, COMPACT_DENSE_INTER, 0x3201, AMP_PROJ),
            seeded_quant(COMPACT_HIDDEN, COMPACT_DENSE_INTER, 0x3202, AMP_PROJ),
            seeded_quant(COMPACT_DENSE_INTER, COMPACT_HIDDEN, 0x3203, AMP_PROJ),
        );
        let model = build_single_layer_model(
            &ctx,
            COMPACT_HIDDEN,
            COMPACT_NUM_EXPERTS,
            AttentionModule::Mla(mla),
            MlpModule::Dense(Box::new(dense)),
        )?;
        model.ensure_kernels()?;
        model.ensure_graph_weights()?;

        let prompt: Vec<u32> = (0..DSA_PREFILL_LEN_U32)
            .map(|i| (i * 13 + 7) % COMPACT_VOCAB_U32)
            .collect();
        let decode_tokens: Vec<u32> = (0..DSA_DECODE_STEPS_U32)
            .map(|i| (i * 17 + 41) % COMPACT_VOCAB_U32)
            .collect();

        let mut cpu_state = model.create_state();
        let mut cpu_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        model.forward_batch(&prompt, &mut cpu_state, Some(&mut cpu_prefill_logits))?;

        let mut cpu_qmv_state = model.create_state();
        if let LayerState::Mla(ref mut mla_cache) = cpu_qmv_state.layers[0] {
            mla_cache.indexer_cache = Some(IndexerKvCache::new_f32(spec.key_dim()));
        }
        let mut cpu_qmv_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        for &tok in &prompt {
            model.forward(&[tok], &mut cpu_qmv_state, &mut cpu_qmv_prefill_logits)?;
        }

        let mut gpu_ref_session = SessionState::for_model(&model);
        gpu_ref_session.set_cpu_logits_required(true);
        let mut gpu_ref_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        for &tok in &prompt {
            let mut sm = DecodeStateMachine::new(
                &model,
                tok,
                &mut gpu_ref_session,
                &mut gpu_ref_prefill_logits,
            )?;
            drive_sm_sync(&mut sm)?;
        }

        let mut gpu_session = SessionState::for_model(&model);
        gpu_session.set_cpu_logits_required(true);
        let mut gpu_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        reset_batched_mla_blocks_total();
        reset_prefill_host_syncs_total();
        prefill(
            &model,
            &prompt,
            &mut gpu_session,
            None,
            &mut gpu_prefill_logits,
        )?;

        assert!(
            batched_mla_blocks_total() >= 1,
            "Engine GPU prefill with MLA+DSA must execute gpu_batched_mla (blocks={})",
            batched_mla_blocks_total()
        );
        assert_eq!(
            prefill_host_syncs_total(),
            1,
            "Engine GPU batched MLA+DSA prefill must complete in 1 chunk fence"
        );
        assert_rel_l2(
            &gpu_prefill_logits,
            &cpu_prefill_logits,
            TOL_MLX_FORWARD_LOGITS,
        );
        assert_rel_l2(
            &gpu_prefill_logits,
            &cpu_qmv_prefill_logits,
            TOL_MLX_FORWARD_LOGITS,
        );
        let gpu_vs_gpu_ref_diff = max_abs_diff(&gpu_prefill_logits, &gpu_ref_prefill_logits);
        assert!(
            gpu_vs_gpu_ref_diff < GPU_REF_MAX_ABS_TOL,
            "MLA+DSA Engine GPU batched prefill vs step-by-step GPU decode max_abs_diff {gpu_vs_gpu_ref_diff} >= {GPU_REF_MAX_ABS_TOL}"
        );

        for (step_idx, &tok) in decode_tokens.iter().enumerate() {
            let mut cpu_step = vec![0.0_f32; COMPACT_VOCAB];
            model.forward(&[tok], &mut cpu_qmv_state, &mut cpu_step)?;

            let mut gpu_ref_step = vec![0.0_f32; COMPACT_VOCAB];
            {
                let mut sm =
                    DecodeStateMachine::new(&model, tok, &mut gpu_ref_session, &mut gpu_ref_step)?;
                drive_sm_sync(&mut sm)?;
            }

            let mut gpu_step = vec![0.0_f32; COMPACT_VOCAB];
            reset_dsa_indexer_key_copy_count();
            {
                let mut sm = DecodeStateMachine::new(&model, tok, &mut gpu_session, &mut gpu_step)?;
                assert!(sm.gpu.is_some() && !sm.is_cpu_fallback);
                drive_sm_sync(&mut sm)?;
            }
            let copies = dsa_indexer_key_copy_count();
            assert_eq!(
                copies, 1,
                "Post-prefill DecodeStateMachine MLA+DSA step {step_idx} must append 1 key row"
            );
            assert_rel_l2(&gpu_step, &cpu_step, TOL_MLX_FORWARD_LOGITS);
            let step_gpu_diff = max_abs_diff(&gpu_step, &gpu_ref_step);
            assert!(
                step_gpu_diff < GPU_REF_MAX_ABS_TOL,
                "MLA+DSA post-prefill GPU decode step {step_idx} vs step-by-step GPU max_abs_diff {step_gpu_diff} >= {GPU_REF_MAX_ABS_TOL}"
            );
        }
        Ok(())
    })
}

#[test]
fn test_engine_try_execute_chunk_kda_batch_gpu_moe_lora_prefill_parity() -> flm_common::Result<()> {
    with_test_lock(|| {
        let Some((ctx, _registry)) = setup_vulkan()? else {
            return Ok(());
        };
        let proj_dim = NUM_ATTENTION_HEADS * KDA_HEAD_DIM;
        let build_kda = |with_lora: bool| -> flm_common::Result<KdaAttention> {
            let mut kda = KdaAttention::new(
                KdaProjections {
                    q_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x4001, AMP_PROJ),
                    k_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x4002, AMP_PROJ),
                    v_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x4003, AMP_PROJ),
                    f_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x4004, AMP_PROJ),
                    b_proj: seeded_quant(COMPACT_HIDDEN, NUM_ATTENTION_HEADS, 0x4005, AMP_PROJ),
                    g_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x4006, AMP_PROJ),
                    o_proj: seeded_quant(proj_dim, COMPACT_HIDDEN, 0x4007, AMP_PROJ),
                },
                KdaCpuWeights {
                    q_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x4101, 0.2),
                    k_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x4102, 0.2),
                    v_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x4103, 0.2),
                    a_log: seeded_f32_vec(NUM_ATTENTION_HEADS, 0x4104, 0.25),
                    dt_bias: seeded_f32_vec(proj_dim, 0x4105, 0.15),
                    o_norm: RmsNorm::new(
                        KDA_HEAD_DIM,
                        RMS_NORM_EPS,
                        seeded_f32_vec(KDA_HEAD_DIM, 0x4106, 0.8),
                    ),
                },
            );
            if with_lora {
                kda.q_lora = Some(seeded_lora(TARGET_KDA_Q, COMPACT_HIDDEN, proj_dim, 0x4201)?);
                kda.o_lora = Some(seeded_lora(TARGET_KDA_O, proj_dim, COMPACT_HIDDEN, 0x4203)?);
            }
            Ok(kda)
        };

        let mut model = build_single_layer_model(
            &ctx,
            COMPACT_HIDDEN,
            COMPACT_NUM_EXPERTS,
            AttentionModule::Kda(build_kda(false)?),
            MlpModule::Moe(build_moe_with_loras(COMPACT_HIDDEN, COMPACT_NUM_EXPERTS)?),
        )?;
        model.ensure_kernels()?;
        model.ensure_graph_weights_with_residency(ExpertResidency::Static)?;
        if let AttentionModule::Kda(ref mut kda) = model.layers[0].attention {
            kda.q_lora = Some(seeded_lora(TARGET_KDA_Q, COMPACT_HIDDEN, proj_dim, 0x4201)?);
            kda.o_lora = Some(seeded_lora(TARGET_KDA_O, proj_dim, COMPACT_HIDDEN, 0x4203)?);
        }

        let prompt: Vec<u32> = (0..KDA_WY_PREFILL_LEN_U32)
            .map(|i| (i * 9 + 3) % COMPACT_VOCAB_U32)
            .collect();

        let mut cpu_state = model.create_state();
        let mut cpu_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        model.forward_batch(&prompt, &mut cpu_state, Some(&mut cpu_prefill_logits))?;

        let mut gpu_session = SessionState::for_model(&model);
        gpu_session.set_cpu_logits_required(true);
        let mut gpu_prefill_logits = vec![0.0_f32; COMPACT_VOCAB];
        reset_kda_batch_gpu_buf_calls_total();
        reset_prefill_host_syncs_total();
        let qmm_before = flm_quant::matmul::qmm_invocations();
        prefill(
            &model,
            &prompt,
            &mut gpu_session,
            None,
            &mut gpu_prefill_logits,
        )?;
        let qmm_delta = flm_quant::matmul::qmm_invocations().saturating_sub(qmm_before);

        assert!(
            kda_batch_gpu_buf_calls_total() >= 1,
            "KDA head_dim=128 + hot-attached LoRA + MoE layer must execute try_execute_chunk_kda_batch_gpu"
        );
        assert_eq!(
            qmm_delta, 0,
            "Pure-GPU KDA+MoE+LoRA prefill must execute 0 host CPU qmm calls"
        );
        assert_eq!(
            prefill_host_syncs_total(),
            1,
            "Pure-GPU KDA+MoE+LoRA prefill must incur 0 mid-layer CPU host sync bounces"
        );
        assert_rel_l2(
            &gpu_prefill_logits,
            &cpu_prefill_logits,
            TOL_MLX_FORWARD_LOGITS,
        );

        let decode_model = build_single_layer_model(
            &ctx,
            COMPACT_HIDDEN,
            COMPACT_NUM_EXPERTS,
            AttentionModule::Kda(build_kda(true)?),
            MlpModule::Moe(build_moe_with_loras(COMPACT_HIDDEN, COMPACT_NUM_EXPERTS)?),
        )?;
        decode_model.ensure_kernels()?;
        decode_model.ensure_graph_weights_with_residency(ExpertResidency::Static)?;
        gpu_session.model_state.sync_from_device(gpu_session.step)?;
        gpu_session.gpu_state = None;

        let next_tok = 77_u32;
        let mut cpu_decode = vec![0.0_f32; COMPACT_VOCAB];
        decode_model.forward(&[next_tok], &mut cpu_state, &mut cpu_decode)?;
        let mut gpu_decode = vec![0.0_f32; COMPACT_VOCAB];
        {
            let mut sm = DecodeStateMachine::new(
                &decode_model,
                next_tok,
                &mut gpu_session,
                &mut gpu_decode,
            )?;
            assert!(sm.gpu.is_some() && !sm.is_cpu_fallback);
            drive_sm_sync(&mut sm)?;
        }
        assert_rel_l2(&gpu_decode, &cpu_decode, TOL_MLX_FORWARD_LOGITS);
        Ok(())
    })
}

#[test]
fn test_moe_router_lora_over_128_experts_parity() -> flm_common::Result<()> {
    with_test_lock(|| {
        let Some((ctx, registry)) = setup_vulkan()? else {
            return Ok(());
        };
        let eval_160 = |with_lora: bool| -> flm_common::Result<(Vec<f32>, Vec<f32>)> {
            let mut experts = Vec::with_capacity(LARGE_EXPERTS);
            for idx in 0..LARGE_EXPERTS {
                let s = 0x9000_u64 + (idx as u64) * 4;
                experts.push(ExpertBundle::new(
                    idx,
                    seeded_quant(SMALL_HIDDEN, COMPACT_MOE_INTER, s, 1.0 / 32.0),
                    seeded_quant(SMALL_HIDDEN, COMPACT_MOE_INTER, s + 1, 1.0 / 32.0),
                    seeded_quant(COMPACT_MOE_INTER, SMALL_HIDDEN, s + 2, 1.0 / 32.0),
                ));
            }
            let mut moe = MoeBlock::new(
                seeded_f32_vec(LARGE_EXPERTS * SMALL_HIDDEN, 0x9501, 0.05),
                vec![0.0_f32; LARGE_EXPERTS],
                QuantLinear::zeros(SMALL_HIDDEN, COMPACT_SHARED_INTER),
                QuantLinear::zeros(SMALL_HIDDEN, COMPACT_SHARED_INTER),
                QuantLinear::zeros(COMPACT_SHARED_INTER, SMALL_HIDDEN),
                experts,
            )?;
            moe.is_softmax_routing = true;
            moe.routed_scaling = 1.0;
            if with_lora {
                let mut bank = PagedExpertLoraBank::new_seeded(
                    0,
                    SMALL_HIDDEN,
                    LARGE_EXPERTS,
                    moe.top_k,
                    COMPACT_LORA_RANK,
                    0.0,
                    0x9601,
                )?;
                bank.router_gate_lora = LoraDelta::new_router_gate(
                    TARGET_ROUTER_GATE,
                    SMALL_HIDDEN,
                    LARGE_EXPERTS,
                    ROUTER_GATE_SCALE,
                    seeded_f32_vec(COMPACT_LORA_RANK * SMALL_HIDDEN, 0x9611, 1.0),
                    seeded_f32_vec(LARGE_EXPERTS * COMPACT_LORA_RANK, 0x9612, 1.0),
                )?;
                moe.set_paged_lora_bank(Some(bank));
            }
            let zero_kda = KdaAttention::new(
                KdaProjections {
                    q_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                    k_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                    v_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                    f_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                    b_proj: QuantLinear::zeros(SMALL_HIDDEN, 2),
                    g_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                    o_proj: QuantLinear::zeros(SMALL_HIDDEN, SMALL_HIDDEN),
                },
                KdaCpuWeights {
                    q_conv_weight: vec![0.0_f32; SMALL_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    k_conv_weight: vec![0.0_f32; SMALL_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    v_conv_weight: vec![0.0_f32; SMALL_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    a_log: vec![0.0_f32; 2],
                    dt_bias: vec![0.0_f32; SMALL_HIDDEN],
                    o_norm: RmsNorm::unity(64),
                },
            );
            let model = build_single_layer_model(
                &ctx,
                SMALL_HIDDEN,
                LARGE_EXPERTS,
                AttentionModule::Kda(zero_kda),
                MlpModule::Moe(moe),
            )?;
            let mut hs = model.create_state();
            let mut hl = vec![0.0_f32; COMPACT_VOCAB];
            model.forward(&[7], &mut hs, &mut hl)?;
            let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
            let mut ds = model.create_state();
            ds.allocate_device(ctx.as_ref(), TEST_MAX_SEQ_LEN)?;
            let mut emb = vec![0.0_f32; SMALL_HIDDEN];
            model.word_embeddings.dequant_row(7, &mut emb);
            let h_buf = ctx.storage_from(&emb).map_err(compute_err)?;
            let arena = ctx.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
            let out_buf = ctx.storage::<f32>(COMPACT_VOCAB).map_err(compute_err)?;
            let mut cmd = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
            model.record_forward(
                &mut cmd,
                &ForwardParams {
                    region_pool: None,
                    kernels: &registry,
                    weights: &gw,
                    state: &ds,
                    h_buf: &h_buf,
                    arena: &arena,
                    out_logits: &out_buf,
                    hidden_clip: model.hidden_clip,
                    clip_counter_buf: None,
                    out_token_id: None,
                    slot_pool: None,
                    profiler: None,
                    taps: None,
                },
            )?;
            cmd.submit_and_wait().map_err(compute_err)?;
            Ok((hl, out_buf.read().map_err(compute_err)?))
        };

        let (_hb, dev_base_160) = eval_160(false)?;
        let (host_lora_160, dev_lora_160) = eval_160(true)?;
        assert!(
            max_abs_diff(&dev_lora_160, &dev_base_160) > MIN_LORA_DIFF,
            "160-expert hidden=128 router_gate_lora must not be dropped"
        );
        assert_rel_l2(&dev_lora_160, &host_lora_160, TOL_MLX_FORWARD_LOGITS);
        Ok(())
    })
}

#[test]
fn test_moe_ordered_split_routed_expert_lora_parity() -> flm_common::Result<()> {
    with_test_lock(|| {
        let Some((ctx, registry)) = setup_vulkan()? else {
            return Ok(());
        };
        let graph_cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
        let graph_cpu_reg = Arc::new(KernelRegistry::new(Arc::clone(&graph_cpu_dev))?);
        for (dev, reg, tol) in [
            (&ctx, &registry, TOL_MLX_FORWARD_LOGITS),
            (&graph_cpu_dev, &graph_cpu_reg, TOL_CPU_GPU_F32),
        ] {
            let moe = build_moe_with_loras(COMPACT_HIDDEN, COMPACT_NUM_EXPERTS)?;
            let zero_kda = KdaAttention::new(
                KdaProjections {
                    q_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                    k_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                    v_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                    f_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                    b_proj: QuantLinear::zeros(COMPACT_HIDDEN, 4),
                    g_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                    o_proj: QuantLinear::zeros(COMPACT_HIDDEN, COMPACT_HIDDEN),
                },
                KdaCpuWeights {
                    q_conv_weight: vec![0.0_f32; COMPACT_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    k_conv_weight: vec![0.0_f32; COMPACT_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    v_conv_weight: vec![0.0_f32; COMPACT_HIDDEN * KDA_CONV_KERNEL_SIZE],
                    a_log: vec![0.0_f32; 4],
                    dt_bias: vec![0.0_f32; COMPACT_HIDDEN],
                    o_norm: RmsNorm::unity(64),
                },
            );
            let model = build_single_layer_model(
                dev,
                COMPACT_HIDDEN,
                COMPACT_NUM_EXPERTS,
                AttentionModule::Kda(zero_kda),
                MlpModule::Moe(moe),
            )?;
            let mut host_state = model.create_state();
            let mut host_logits = vec![0.0_f32; COMPACT_VOCAB];
            model.forward(&[19], &mut host_state, &mut host_logits)?;
            let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
            let mut ds = model.create_state();
            ds.allocate_device(dev.as_ref(), TEST_MAX_SEQ_LEN)?;
            let mut emb = vec![0.0_f32; COMPACT_HIDDEN];
            model.word_embeddings.dequant_row(19, &mut emb);
            let h_buf = dev.storage_from(&emb).map_err(compute_err)?;
            let arena = dev.storage::<u32>(TEST_ARENA_WORDS).map_err(compute_err)?;
            let out_buf = dev.storage::<f32>(COMPACT_VOCAB).map_err(compute_err)?;
            let idx_buf = dev.storage::<u32>(8).map_err(compute_err)?;
            let w_buf = dev.storage::<f32>(8).map_err(compute_err)?;
            let params = ForwardParams {
                region_pool: None,
                kernels: reg,
                weights: &gw,
                state: &ds,
                h_buf: &h_buf,
                arena: &arena,
                out_logits: &out_buf,
                hidden_clip: model.hidden_clip,
                clip_counter_buf: None,
                out_token_id: None,
                slot_pool: None,
                profiler: None,
                taps: None,
            };
            let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(compute_err)?;
            model.record_layer_router(&mut cmd, &params, LayerIdx::new(0), &idx_buf, &w_buf)?;
            cmd.submit_and_wait().map_err(compute_err)?;
            let routed_idx = idx_buf.read().map_err(compute_err)?;
            let res_buf = dev
                .storage_from(&routed_idx[..RESIDENT_SPLIT_COUNT])
                .map_err(compute_err)?;
            let miss_buf = dev
                .storage_from(&routed_idx[RESIDENT_SPLIT_COUNT..])
                .map_err(compute_err)?;
            let mut cmd2 = CommandStream::recording(Arc::clone(dev)).map_err(compute_err)?;
            model.record_layer_resident_routed_and_shared_uncombined(
                &mut cmd2,
                &params,
                LayerIdx::new(0),
                &res_buf,
                RESIDENT_SPLIT_COUNT,
            )?;
            model.record_layer_missing_routed_moe_finish_ordered(
                &mut cmd2,
                &params,
                &OrderedMissingRoutedMoeArgs {
                    layer_idx: LayerIdx::new(0),
                    indices: &miss_buf,
                    ordered_indices: &idx_buf,
                    ordered_router_weights: &w_buf,
                    resident_count: RESIDENT_SPLIT_COUNT,
                    missing_count: MISSING_SPLIT_COUNT,
                    row_perm_nibbles: IDENTITY_PERM_8,
                },
            )?;
            model.record_head(&mut cmd2, &params)?;
            cmd2.submit_and_wait().map_err(compute_err)?;
            let split_logits = out_buf.read().map_err(compute_err)?;
            assert_rel_l2(&split_logits, &host_logits, tol);
        }
        Ok(())
    })
}

#[test]
fn test_kda_wy_multi_slice_over_256_tokens_prefill_parity() -> flm_common::Result<()> {
    const MULTI_SLICE_PREFILL_TOKENS: u32 = 320;
    const MULTI_SLICE_MAX_POS: usize = 512;

    with_test_lock(|| {
        let Some((ctx, _registry)) = setup_vulkan()? else {
            return Ok(());
        };
        let proj_dim = NUM_ATTENTION_HEADS * KDA_HEAD_DIM;
        let kda = KdaAttention::new(
            KdaProjections {
                q_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x5001, AMP_PROJ),
                k_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x5002, AMP_PROJ),
                v_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x5003, AMP_PROJ),
                f_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x5004, AMP_PROJ),
                b_proj: seeded_quant(COMPACT_HIDDEN, NUM_ATTENTION_HEADS, 0x5005, AMP_PROJ),
                g_proj: seeded_quant(COMPACT_HIDDEN, proj_dim, 0x5006, AMP_PROJ),
                o_proj: seeded_quant(proj_dim, COMPACT_HIDDEN, 0x5007, AMP_PROJ),
            },
            KdaCpuWeights {
                q_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x5101, 0.2),
                k_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x5102, 0.2),
                v_conv_weight: seeded_f32_vec(proj_dim * KDA_CONV_KERNEL_SIZE, 0x5103, 0.2),
                a_log: seeded_f32_vec(NUM_ATTENTION_HEADS, 0x5104, 0.25),
                dt_bias: seeded_f32_vec(proj_dim, 0x5105, 0.15),
                o_norm: RmsNorm::new(
                    KDA_HEAD_DIM,
                    RMS_NORM_EPS,
                    seeded_f32_vec(KDA_HEAD_DIM, 0x5106, 0.8),
                ),
            },
        );
        let dense = DenseMlp::new(
            seeded_quant(COMPACT_HIDDEN, COMPACT_DENSE_INTER, 0x5201, AMP_PROJ),
            seeded_quant(COMPACT_HIDDEN, COMPACT_DENSE_INTER, 0x5202, AMP_PROJ),
            seeded_quant(COMPACT_DENSE_INTER, COMPACT_HIDDEN, 0x5203, AMP_PROJ),
        );
        let mut model = build_single_layer_model(
            &ctx,
            COMPACT_HIDDEN,
            0,
            AttentionModule::Kda(kda),
            MlpModule::Dense(Box::new(dense)),
        )?;
        model.config.max_position_embeddings = MULTI_SLICE_MAX_POS;
        model.ensure_kernels()?;
        model.ensure_graph_weights_with_residency(ExpertResidency::Static)?;

        let prompt: Vec<u32> = (0..MULTI_SLICE_PREFILL_TOKENS)
            .map(|i| (i * 11 + 5) % COMPACT_VOCAB_U32)
            .collect();

        let mut cpu_state = model.create_state();
        let mut cpu_logits = vec![0.0_f32; COMPACT_VOCAB];
        model.forward_batch(&prompt, &mut cpu_state, Some(&mut cpu_logits))?;

        // 1. Base model (no hot-attached LoRA): exercises `try_record_batched_kda_attention`
        //    mid-chunk flush at `MAX_UNFLUSHED_CHUNK_TOKENS = 256` (128 + 128 -> flush -> 64).
        let mut gpu_session_fast = SessionState::for_model(&model);
        gpu_session_fast.set_cpu_logits_required(true);
        let mut gpu_logits_fast = vec![0.0_f32; COMPACT_VOCAB];
        flm_engine::prefill::reset_batched_kda_blocks_total();
        prefill(
            &model,
            &prompt,
            &mut gpu_session_fast,
            None,
            &mut gpu_logits_fast,
        )?;
        assert_eq!(
            flm_engine::prefill::batched_kda_blocks_total(),
            3,
            "320-token fast batched KDA prefill must record 3 blocks (128 + 128 + 64)"
        );
        assert_rel_l2(&gpu_logits_fast, &cpu_logits, TOL_MLX_FORWARD_LOGITS);

        // 2. Hot-attached KDA LoRA: exercises `try_execute_chunk_kda_batch_gpu` 256 + 64 sub-slicing.
        if let AttentionModule::Kda(ref mut kda_mut) = model.layers[0].attention {
            kda_mut.q_lora = Some(seeded_lora(TARGET_KDA_Q, COMPACT_HIDDEN, proj_dim, 0x5301)?);
        }
        let mut cpu_state_lora = model.create_state();
        let mut cpu_logits_lora = vec![0.0_f32; COMPACT_VOCAB];
        model.forward_batch(&prompt, &mut cpu_state_lora, Some(&mut cpu_logits_lora))?;

        let mut gpu_session = SessionState::for_model(&model);
        gpu_session.set_cpu_logits_required(true);
        let mut gpu_logits = vec![0.0_f32; COMPACT_VOCAB];
        reset_kda_batch_gpu_buf_calls_total();
        prefill(&model, &prompt, &mut gpu_session, None, &mut gpu_logits)?;

        assert_eq!(
            kda_batch_gpu_buf_calls_total(),
            2,
            "320-token WY KDA prefill must slice into 256 + 64 GPU sub-batches (preventing TDR)"
        );
        assert_rel_l2(&gpu_logits, &cpu_logits_lora, TOL_MLX_FORWARD_LOGITS);
        Ok(())
    })
}
