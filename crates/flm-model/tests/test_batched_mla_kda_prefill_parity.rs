// verification-level: V5
//! Acceptance test for L83.A.5: Batched MLA & KDA Attention Projections & `RMSNorms`
//! during multi-token prefill parity with token-by-token prefill.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, KdaSpec,
    LayerIdx, LayerPlan, MlaSpec, MlpKind, MlpSpec, ModelSpec, NormKind, NormSpec, QuantScheme,
    ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
};
use flm_model::{
    Model, ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, ModelState},
    modules::{
        dense_mlp::DenseMlp,
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::QuantLinear,
        mla::{MlaAttention, MlaProjections},
        norm::RmsNorm,
    },
    qmm_invocations, qmv_invocations, reset_matmul_telemetry,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, assert_rel_l2};
use gpu_compute::vulkan::Context;

const TEST_HIDDEN: usize = 128;
const TEST_INTER: usize = 256;
const TEST_VOCAB: usize = 256;
const TEST_HEADS: usize = 4;
const TEST_HEAD_DIM: usize = 32;
const TEST_PROJ_DIM: usize = 128; // TEST_HEADS * TEST_HEAD_DIM
const TEST_CONV_KERNEL: usize = 4;

const TEST_Q_RANK: usize = 64;
const TEST_KV_RANK: usize = 64;
const TEST_QK_NOPE_DIM: usize = 16;
const TEST_QK_ROPE_HEAD_DIM: usize = 16;
const TEST_V_HEAD_DIM: usize = 32;
const TEST_QK_HEAD_DIM: usize = 32; // NOPE + ROPE

const PREFILL_CHUNK_M64: u32 = 64;
const TEST_VOCAB_U32: u32 = 256;
const EXPECTED_ABSORBED_PROJECTION_MATRICES: u64 = 17;
const EXPECTED_EXPANDED_PROJECTION_MATRICES: u64 = 18;
const EXPECTED_ABSORBED_QMV_CALLS: u64 = 1 + (PREFILL_CHUNK_M64 as u64) * (TEST_HEADS as u64);
const EXPECTED_EXPANDED_QMV_CALLS: u64 = 1;
const SEED_BASE: u64 = 83_005;

fn make_deterministic_quant(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_f.saturating_mul(in_f.div_euclid(8));
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        let b = rng.next().to_le_bytes();
        w_q.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    let groups = out_f.saturating_mul(in_f.div_euclid(64));
    let scales = vec![half::bf16::from_f32(0.02); groups];
    let biases = vec![half::bf16::from_f32(0.01); groups];
    QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
}

fn build_test_kda_mla_model() -> Model {
    let Ok(ctx_raw) = Context::new() else {
        panic!("Vulkan context required for test execution");
    };
    let ctx = Arc::new(ctx_raw);

    let plan_kda = LayerPlan::new(
        LayerIdx::new(0),
        AttentionKind::Kda,
        CfgIdx::new(0),
        MlpKind::Dense,
        CfgIdx::new(0),
    );
    let plan_mla = LayerPlan::new(
        LayerIdx::new(1),
        AttentionKind::Mla,
        CfgIdx::new(1),
        MlpKind::Dense,
        CfgIdx::new(0),
    );
    let plans = vec![plan_kda, plan_mla];

    // Layer 0: KDA Attention
    let kda_proj = KdaProjections {
        q_proj: make_deterministic_quant(TEST_HIDDEN, TEST_PROJ_DIM, SEED_BASE + 1),
        k_proj: make_deterministic_quant(TEST_HIDDEN, TEST_PROJ_DIM, SEED_BASE + 2),
        v_proj: make_deterministic_quant(TEST_HIDDEN, TEST_PROJ_DIM, SEED_BASE + 3),
        f_proj: make_deterministic_quant(TEST_HIDDEN, TEST_PROJ_DIM, SEED_BASE + 4),
        b_proj: make_deterministic_quant(TEST_HIDDEN, TEST_HEADS, SEED_BASE + 5),
        g_proj: make_deterministic_quant(TEST_HIDDEN, TEST_PROJ_DIM, SEED_BASE + 6),
        o_proj: make_deterministic_quant(TEST_PROJ_DIM, TEST_HIDDEN, SEED_BASE + 7),
    };
    let kda_weights = KdaCpuWeights {
        q_conv_weight: vec![0.05; TEST_PROJ_DIM * TEST_CONV_KERNEL],
        k_conv_weight: vec![0.05; TEST_PROJ_DIM * TEST_CONV_KERNEL],
        v_conv_weight: vec![0.05; TEST_PROJ_DIM * TEST_CONV_KERNEL],
        a_log: vec![-0.5; TEST_HEADS],
        dt_bias: vec![0.1; TEST_PROJ_DIM],
        o_norm: RmsNorm::unity(TEST_HEAD_DIM),
    };
    let kda_module = KdaAttention::new(kda_proj, kda_weights);
    let dense_mlp_0 = DenseMlp::new(
        make_deterministic_quant(TEST_HIDDEN, TEST_INTER, SEED_BASE + 8),
        make_deterministic_quant(TEST_HIDDEN, TEST_INTER, SEED_BASE + 9),
        make_deterministic_quant(TEST_INTER, TEST_HIDDEN, SEED_BASE + 10),
    );

    let layer_0 = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan: plan_kda,
        input_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Kda(kda_module),
        post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense_mlp_0)),
        prerouter: None,
    };

    // Layer 1: MLA Attention
    let q_dim = TEST_HEADS * TEST_QK_HEAD_DIM;
    let kv_dim = TEST_KV_RANK + TEST_QK_ROPE_HEAD_DIM;
    let v_dim = TEST_HEADS * TEST_V_HEAD_DIM;
    let mla_proj = MlaProjections {
        q_a_proj: make_deterministic_quant(TEST_HIDDEN, TEST_Q_RANK, SEED_BASE + 11),
        q_a_layernorm: RmsNorm::unity(TEST_Q_RANK),
        q_b_proj: make_deterministic_quant(TEST_Q_RANK, q_dim, SEED_BASE + 12),
        kv_a_proj_with_mqa: make_deterministic_quant(TEST_HIDDEN, kv_dim, SEED_BASE + 13),
        kv_a_layernorm: RmsNorm::unity(TEST_KV_RANK),
        kv_b_proj: make_deterministic_quant(
            TEST_KV_RANK,
            TEST_HEADS * (TEST_QK_NOPE_DIM + TEST_V_HEAD_DIM),
            SEED_BASE + 14,
        ),
        g_proj: None,
        dense: make_deterministic_quant(v_dim, TEST_HIDDEN, SEED_BASE + 15),
    };
    let mla_module = MlaAttention::new(mla_proj, flm_ops::kernels::rope::ROPE_THETA)
        .expect("Valid MLA test module");
    let dense_mlp_1 = DenseMlp::new(
        make_deterministic_quant(TEST_HIDDEN, TEST_INTER, SEED_BASE + 16),
        make_deterministic_quant(TEST_HIDDEN, TEST_INTER, SEED_BASE + 17),
        make_deterministic_quant(TEST_INTER, TEST_HIDDEN, SEED_BASE + 18),
    );

    let layer_1 = DecoderLayer {
        layer_idx: LayerIdx::new(1),
        plan: plan_mla,
        input_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla_module),
        post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense_mlp_1)),
        prerouter: None,
    };

    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: TEST_VOCAB,
            hidden_size: TEST_HIDDEN,
            num_hidden_layers: 2,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-5,
        },
        attn_cfgs: vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: flm_common::HeadCount(TEST_HEADS),
                head_dim: TEST_HEAD_DIM,
                conv_kernel_size: TEST_CONV_KERNEL,
                conv_dim: TEST_PROJ_DIM,
            }),
            AttentionSpec::Mla(MlaSpec {
                q_lora_rank: TEST_Q_RANK,
                kv_lora_rank: TEST_KV_RANK,
                qk_nope_head_dim: TEST_QK_NOPE_DIM,
                qk_rope_head_dim: TEST_QK_ROPE_HEAD_DIM,
                v_head_dim: TEST_V_HEAD_DIM,
                num_heads: flm_common::HeadCount(TEST_HEADS),
            }),
        ],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: TEST_INTER,
            act: ActKind::Silu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };

    let config = ModelConfig::from_spec(&spec);
    let word_embeddings = make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, SEED_BASE + 19);
    let lm_head = make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, SEED_BASE + 20);
    let final_norm = RmsNorm::unity(TEST_HIDDEN);

    Model::new(
        ctx,
        config,
        plans,
        word_embeddings,
        vec![layer_0, layer_1],
        final_norm,
        lm_head,
    )
}

#[test]
fn test_batched_mla_kda_prefill_parity_and_telemetry() {
    let model = build_test_kda_mla_model();

    // 64 tokens deterministic sequence (M = 64 < MLA_CROSSOVER_QUERY_COUNT = 170 -> absorbed MLA)
    let tokens: Vec<u32> = (0..PREFILL_CHUNK_M64)
        .map(|i| (i * 17 + 3) % TEST_VOCAB_U32)
        .collect();

    // 1. Batched prefill over single chunk M=64
    reset_matmul_telemetry();
    let mut state_batched = ModelState::for_model(&model);
    let mut logits_batched = vec![0.0f32; TEST_VOCAB];
    model
        .forward(&tokens, &mut state_batched, &mut logits_batched)
        .expect("Batched forward succeeded");

    let batched_qmm_calls = qmm_invocations();
    let single_tok_qmv_calls = qmv_invocations();

    // 17 projections for M < MLA_CROSSOVER_QUERY_COUNT (absorbed MLA folds kv_b_proj per head):
    // Layer 0 (KDA): q, k, v, f, b, g, o (7) + gate, up, down (3) = 10
    // Layer 1 (MLA): q_a, q_b, kv_a, dense (4) + gate, up, down (3) = 7
    // Total qmm = 17
    assert_eq!(
        batched_qmm_calls, EXPECTED_ABSORBED_PROJECTION_MATRICES,
        "Batched prefill (M < MLA_CROSSOVER_QUERY_COUNT) must invoke 17 qmms across M tokens"
    );
    assert_eq!(
        single_tok_qmv_calls, EXPECTED_ABSORBED_QMV_CALLS,
        "Absorbed MLA prefill must invoke 1 lm_head qmv + M * num_heads W_UV row-range qmvs"
    );

    // 2. Token-by-token prefill over same 64 tokens
    let mut state_step = ModelState::for_model(&model);
    let mut logits_step = vec![0.0f32; TEST_VOCAB];
    for &tok in &tokens {
        model
            .forward(&[tok], &mut state_step, &mut logits_step)
            .expect("Token-by-token forward succeeded");
    }

    // 3. Parity assertion for M=64 absorbed batch vs token-by-token
    assert_rel_l2(&logits_batched, &logits_step, TOL_CPU_GPU_F32);

    // 4. Expanded MLA batch prefill (M = MLA_CROSSOVER_QUERY_COUNT = 170 -> 18 qmm calls including kv_b_proj, 1 qmv call for lm_head)
    let crossover_m = u32::try_from(flm_common::MLA_CROSSOVER_QUERY_COUNT)
        .expect("MLA_CROSSOVER_QUERY_COUNT fits u32");
    let tokens_expanded: Vec<u32> = (0..crossover_m)
        .map(|i| (i * 17 + 3) % TEST_VOCAB_U32)
        .collect();
    reset_matmul_telemetry();
    let mut state_expanded = ModelState::for_model(&model);
    let mut logits_expanded = vec![0.0f32; TEST_VOCAB];
    model
        .forward(&tokens_expanded, &mut state_expanded, &mut logits_expanded)
        .expect("Expanded batched forward succeeded");
    assert_eq!(
        qmm_invocations(),
        EXPECTED_EXPANDED_PROJECTION_MATRICES,
        "Batched prefill (M >= MLA_CROSSOVER_QUERY_COUNT) must invoke 18 qmms (including kv_b_proj)"
    );
    assert_eq!(
        qmv_invocations(),
        EXPECTED_EXPANDED_QMV_CALLS,
        "Expanded MLA batched prefill must invoke qmv only once (for lm_head on last token)"
    );
}
