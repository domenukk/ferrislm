// verification-level: V5
//! V5 integration suite for `L173.D.1` (Part 2):
//! 1. End-to-end `Model` GPU decode with `AttentionModule::Mla` (single-split, Split-K, and DSA)
//!    verifying `MlaQ4Kernels` (`ID_MLA_DECODE_Q4`, `ID_MLA_ABSORB_Q_Q4` + `ID_MLA_DECODE_REDUCE_Q4`,
//!    and `ID_MLA_DECODE_DSA_Q4`) dispatch on Vulkan and match CPU `MlaAttention::forward`.
//! 2. Process-wide cross-thread inheritance of `with_exact_f32_activations` across spawned worker
//!    threads plus GGUF `Q4_0` and `Q4_K` `QuantLinear` exact-`f32` activation evaluation.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, CfgIdx, Error, HeadCount, KvPrecision, LayerIdx, LayerPlan, MlaSpec, MlpKind,
    Result,
};
use flm_model::{
    DecoderLayer, DenseMlp, ModelConfig, QuantLinear, RmsNorm,
    model::{
        AttentionModule, ForwardParams, LayerState, MlpModule, Model,
        graph_weights::{AttentionWeights, ExpertResidency, GraphWeights},
    },
    modules::{
        linear::RepackedTiles,
        mla::{DsaLightningIndexer, DsaSpec, IndexerKvCache, MlaAttention, MlaProjections},
    },
};
use flm_ops::{
    KernelRegistry,
    kernels::mla::{
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM,
        MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM, device_supports_mla_q4, mla_q4_decode_dispatches,
        mla_q4_dsa_dispatches, mla_q4_splitk_dispatches, reset_mla_q4_telemetry,
    },
};
use flm_quant::{
    BLOCK_Q4_0_BYTES, BlockQ4_K, Estimator, GgufTile4x8Matrix, Q4_0x8Matrix, QK_K,
    matmul::QuantizedMatrix,
    q8_act::{
        is_exact_f32_activations_forced, q8_act_dot_invocations, reset_q8_act_telemetry,
        with_exact_f32_activations,
    },
    quantize_affine4_row_bf16, repack_q4_k_tile_4x8, repack_q4_tile_4x8,
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};
use half::{bf16, f16};

const MLA_GROUP_SIZE: usize = 64;
const MLA_DENSE_INTERMEDIATE_SIZE: usize = 128;

const MLA_TEST_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 64,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 1,
  "num_attention_heads": 16,
  "num_key_value_heads": 16,
  "head_dim": 128,
  "vocab_size": 128,
  "max_position_embeddings": 320,
  "num_experts": 0,
  "num_experts_per_tok": 0,
  "n_group": 1,
  "topk_group": 1,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 1.0,
  "first_k_dense_replace": 1,
  "layer_group_size": 1,
  "q_lora_rank": 64,
  "kv_lora_rank": 512,
  "qk_head_dim": 192,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "rotary_dim": 64,
  "v_head_dim": 128,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

const MLA_HIDDEN_SIZE: usize = 64;
const MLA_VOCAB_SIZE: usize = 128;
const MLA_Q_LORA_RANK: usize = 64;
const MLA_ROPE_THETA: f64 = 10_000.0;
const MLA_MAX_SEQ_LEN: usize = 320;
const MLA_SPLITK_SEQ_LEN: usize = 260;
const MLA_DSA_HISTORY_LEN: usize = 12;
const MLA_DSA_N_HEADS: u32 = 4;
const MLA_DSA_HEAD_DIM: u32 = 64;
const MLA_DSA_TOPK: u32 = 4;
const MLA_ARENA_WORDS: usize = 512 * 1024;
const MLA_Q4_REL_L2_TOL: f64 = 1.5e-2;

const EXACT_ACT_IN_FEATURES: usize = 256;
const EXACT_ACT_OUT_FEATURES: usize = 16;
const EXACT_ACT_BATCH_TOKENS: usize = 3;
const EXACT_ACT_REL_L2_TOL: f64 = 1e-6;

fn compute_err(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn build_seeded_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed: u64,
) -> Result<QuantLinear> {
    let mut dense = vec![0.0_f32; out_features * in_features];
    for (idx, val) in dense.iter_mut().enumerate() {
        let mix = seed
            .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .rotate_left(17);
        let centered = f32::from((mix & 0xFF) as u8) - 127.5;
        *val = centered * 0.0025;
    }
    let words_per_row = flm_quant::packed_row_words(in_features);
    let groups_per_row =
        flm_quant::num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let mut w_q = vec![0_u32; out_features * words_per_row];
    let mut scales = vec![bf16::ZERO; out_features * groups_per_row];
    let mut biases = vec![bf16::ZERO; out_features * groups_per_row];
    for (((row_f32, w_row), s_row), b_row) in dense
        .chunks_exact(in_features)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales.chunks_exact_mut(groups_per_row))
        .zip(biases.chunks_exact_mut(groups_per_row))
    {
        quantize_affine4_row_bf16(
            row_f32,
            group_size,
            Estimator::RoundToNearest,
            w_row,
            bytemuck::cast_slice_mut(s_row),
            bytemuck::cast_slice_mut(b_row),
        )?;
    }
    Ok(QuantLinear::new(
        in_features,
        out_features,
        group_size,
        w_q,
        scales,
        biases,
    ))
}

fn build_standard_mla_model(ctx: &Arc<dyn ComputeDevice>, with_dsa: bool) -> Result<Model> {
    let mla_spec = MlaSpec {
        q_lora_rank: MLA_Q_LORA_RANK,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: MLA_QK_NOPE_DIM,
        qk_rope_head_dim: MLA_QK_ROPE_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(MLA_NUM_HEADS),
    };
    let mut mla = MlaAttention::from_spec(
        MlaProjections {
            q_a_proj: build_seeded_quant_linear(
                MLA_HIDDEN_SIZE,
                MLA_Q_LORA_RANK,
                MLA_GROUP_SIZE,
                0xA101,
            )?,
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: build_seeded_quant_linear(
                MLA_Q_LORA_RANK,
                MLA_NUM_HEADS * MLA_QK_HEAD_DIM,
                MLA_GROUP_SIZE,
                0xA102,
            )?,
            kv_a_proj_with_mqa: build_seeded_quant_linear(
                MLA_HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                MLA_GROUP_SIZE,
                0xA103,
            )?,
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: build_seeded_quant_linear(
                MLA_KV_LORA_RANK,
                MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
                MLA_GROUP_SIZE,
                0xA104,
            )?,
            g_proj: Some(build_seeded_quant_linear(
                MLA_HIDDEN_SIZE,
                MLA_NUM_HEADS,
                MLA_GROUP_SIZE,
                0xA105,
            )?),
            dense: build_seeded_quant_linear(
                MLA_NUM_HEADS * MLA_V_HEAD_DIM,
                MLA_HIDDEN_SIZE,
                MLA_GROUP_SIZE,
                0xA106,
            )?,
        },
        &mla_spec,
        MLA_ROPE_THETA,
    );
    assert!(mla.is_standard_dims());

    if with_dsa {
        let dsa_spec = DsaSpec {
            index_n_heads: MLA_DSA_N_HEADS,
            index_head_dim: MLA_DSA_HEAD_DIM,
            index_topk: MLA_DSA_TOPK,
        };
        mla.dsa_indexer = Some(DsaLightningIndexer::new(
            dsa_spec,
            build_seeded_quant_linear(
                MLA_Q_LORA_RANK,
                dsa_spec.query_total_dim(),
                MLA_GROUP_SIZE,
                0xD5A1,
            )?,
            build_seeded_quant_linear(MLA_HIDDEN_SIZE, dsa_spec.key_dim(), MLA_GROUP_SIZE, 0xD5A2)?,
            RmsNorm::unity(dsa_spec.key_dim()),
            build_seeded_quant_linear(
                MLA_HIDDEN_SIZE,
                MLA_DSA_N_HEADS as usize,
                MLA_GROUP_SIZE,
                0xD5A3,
            )?,
            MLA_ROPE_THETA,
        ));
    }

    let dense_mlp = DenseMlp::new(
        build_seeded_quant_linear(
            MLA_HIDDEN_SIZE,
            MLA_DENSE_INTERMEDIATE_SIZE,
            MLA_GROUP_SIZE,
            0xB201,
        )?,
        build_seeded_quant_linear(
            MLA_HIDDEN_SIZE,
            MLA_DENSE_INTERMEDIATE_SIZE,
            MLA_GROUP_SIZE,
            0xB202,
        )?,
        build_seeded_quant_linear(
            MLA_DENSE_INTERMEDIATE_SIZE,
            MLA_HIDDEN_SIZE,
            MLA_GROUP_SIZE,
            0xB203,
        )?,
    );
    let plan = LayerPlan {
        layer_idx: LayerIdx::new(0),
        attention: AttentionKind::Mla,
        attn_cfg: CfgIdx::new(0),
        mlp: MlpKind::Dense,
        mlp_cfg: CfgIdx::new(0),
    };
    let decoder_layer = DecoderLayer {
        layer_idx: LayerIdx::new(0),
        plan,
        input_layernorm: RmsNorm::unity(MLA_HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(mla),
        post_attention_layernorm: RmsNorm::unity(MLA_HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp: MlpModule::Dense(Box::new(dense_mlp)),
        prerouter: None,
    };

    let mut cfg = ModelConfig::from_json_str(MLA_TEST_CONFIG_JSON)?;
    cfg.hidden_size = MLA_HIDDEN_SIZE;
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = MLA_VOCAB_SIZE;
    cfg.max_position_embeddings = MLA_MAX_SEQ_LEN;
    cfg.num_attention_heads = MLA_NUM_HEADS;
    cfg.qk_head_dim = MLA_QK_HEAD_DIM;
    cfg.qk_nope_head_dim = MLA_QK_NOPE_DIM;
    cfg.qk_rope_head_dim = MLA_QK_ROPE_DIM;
    cfg.rotary_dim = MLA_QK_ROPE_DIM;
    cfg.v_head_dim = MLA_V_HEAD_DIM;
    cfg.kv_lora_rank = MLA_KV_LORA_RANK;
    cfg.q_lora_rank = MLA_Q_LORA_RANK;
    cfg.rope_theta = MLA_ROPE_THETA;

    let embed = build_seeded_quant_linear(MLA_HIDDEN_SIZE, MLA_VOCAB_SIZE, MLA_GROUP_SIZE, 0xC301)?;
    let lm_head =
        build_seeded_quant_linear(MLA_HIDDEN_SIZE, MLA_VOCAB_SIZE, MLA_GROUP_SIZE, 0xC302)?;
    Ok(Model::new(
        Arc::clone(ctx),
        cfg,
        vec![plan],
        embed,
        vec![decoder_layer],
        RmsNorm::unity(MLA_HIDDEN_SIZE),
        lm_head,
    ))
}

#[test]
fn test_end_to_end_model_mla_q4_standard_splitk_and_dsa_vulkan_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk_ctx = Arc::new(Context::new().map_err(compute_err)?);
    let ctx: Arc<dyn ComputeDevice> = vk_ctx;
    if !device_supports_mla_q4(ctx.caps()) {
        return Ok(());
    }

    let model = build_standard_mla_model(&ctx, false)?;
    let reg = Arc::new(KernelRegistry::new(Arc::clone(&ctx))?);
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let lw0 = gw.layer(LayerIdx::new(0))?;
    let AttentionWeights::Mla(ref mla_w) = lw0.attention else {
        return Err(Error::Config("expected MlaWeights on layer 0".to_owned()));
    };
    assert!(
        mla_w.kv_b.is_some(),
        "MlaWeights::kv_b (4-bit DevicePackedQ4Weights) must be uploaded when device_supports_mla_q4"
    );

    // 2(a). Standard single-split MLA Q4 decode (`seq_len = 1, 2, 3`)
    reset_mla_q4_telemetry();
    let mut cpu_state = model.create_state();
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(ctx.as_ref(), MLA_MAX_SEQ_LEN)?;
    let arena = ctx.storage::<u32>(MLA_ARENA_WORDS).map_err(compute_err)?;
    let out_buf = ctx.storage::<f32>(MLA_VOCAB_SIZE).map_err(compute_err)?;

    for (step_idx, tok) in [5_u32, 19, 37].into_iter().enumerate() {
        let mut cpu_logits = vec![0.0_f32; MLA_VOCAB_SIZE];
        with_exact_f32_activations(|| model.forward(&[tok], &mut cpu_state, &mut cpu_logits))?;

        let mut emb = vec![0.0_f32; MLA_HIDDEN_SIZE];
        model.word_embeddings.dequant_row(tok as usize, &mut emb);
        let h_buf = ctx.storage_from(&emb).map_err(compute_err)?;
        let mut cmd = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
        model.record_forward(
            &mut cmd,
            &ForwardParams {
                kernels: &reg,
                weights: &gw,
                state: &gpu_state,
                h_buf: &h_buf,
                arena: &arena,
                region_pool: None,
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
        if let Some(LayerState::Mla(cache)) = gpu_state.layers.get_mut(0) {
            cache.advance();
        }
        let gpu_logits = out_buf.read().map_err(compute_err)?;
        let l2 = rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            l2 < MLA_Q4_REL_L2_TOL,
            "Single-split MLA Q4 GPU decode step {step_idx} diverged from CPU MlaAttention::forward: rel_l2={l2:.6e}"
        );
    }
    assert_eq!(
        mla_q4_decode_dispatches(),
        3,
        "Expected 3 single-split ID_MLA_DECODE_Q4 dispatches across 3 decode steps"
    );

    // 2(b). Split-K MLA Q4 decode (`seq_len = 260 >= 256`, exercising `absorb_q_q4` + `splitk` + `reduce_q4`)
    reset_mla_q4_telemetry();
    let mut cpu_sk_state = model.create_state();
    if let Some(LayerState::Mla(cache)) = cpu_sk_state.layers.get_mut(0) {
        let mut latent = [0.0_f32; MLA_KV_LORA_RANK];
        let mut k_pe = [0.0_f32; MLA_QK_ROPE_DIM];
        for t in 0..(MLA_SPLITK_SEQ_LEN - 1) {
            for (i, slot) in latent.iter_mut().enumerate() {
                *slot = (f32::from(((t * 17 + i) % 53).to_le_bytes()[0]) - 26.0) * 0.012;
            }
            for (i, slot) in k_pe.iter_mut().enumerate() {
                *slot = (f32::from(((t * 11 + i) % 41).to_le_bytes()[0]) - 20.0) * 0.015;
            }
            cache.push(&latent, &k_pe);
        }
    }
    let mut gpu_sk_state = cpu_sk_state.clone();
    gpu_sk_state.allocate_device(ctx.as_ref(), MLA_MAX_SEQ_LEN)?;
    gpu_sk_state.sync_to_device()?;

    let mut cpu_sk_logits = vec![0.0_f32; MLA_VOCAB_SIZE];
    with_exact_f32_activations(|| model.forward(&[23], &mut cpu_sk_state, &mut cpu_sk_logits))?;

    let mut emb_sk = vec![0.0_f32; MLA_HIDDEN_SIZE];
    model.word_embeddings.dequant_row(23, &mut emb_sk);
    let h_sk = ctx.storage_from(&emb_sk).map_err(compute_err)?;
    let mut cmd_sk = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
    model.record_forward(
        &mut cmd_sk,
        &ForwardParams {
            kernels: &reg,
            weights: &gw,
            state: &gpu_sk_state,
            h_buf: &h_sk,
            arena: &arena,
            region_pool: None,
            out_logits: &out_buf,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        },
    )?;
    cmd_sk.submit_and_wait().map_err(compute_err)?;
    let gpu_sk_logits = out_buf.read().map_err(compute_err)?;
    assert_eq!(
        mla_q4_splitk_dispatches(),
        1,
        "Expected 1 Split-K MLA Q4 dispatch at seq_len={MLA_SPLITK_SEQ_LEN}"
    );
    let sk_l2 = rel_l2(&gpu_sk_logits, &cpu_sk_logits);
    assert!(
        sk_l2 < MLA_Q4_REL_L2_TOL,
        "Split-K MLA Q4 GPU decode diverged from CPU MlaAttention::forward: rel_l2={sk_l2:.6e}"
    );

    // 2(c). DSA Sparse MLA Q4 decode (`ID_MLA_DECODE_DSA_Q4` with active `DsaLightningIndexer`)
    let dsa_model = build_standard_mla_model(&ctx, true)?;
    let gw_dsa = GraphWeights::upload_with_residency(&dsa_model, ExpertResidency::Static)?;
    let mut cpu_dsa_state = dsa_model.create_state();
    for t in 0..MLA_DSA_HISTORY_LEN {
        let mut step_logits = vec![0.0_f32; MLA_VOCAB_SIZE];
        let tok = u32::try_from(3 + t).map_err(compute_err)?;
        with_exact_f32_activations(|| {
            dsa_model.forward(&[tok], &mut cpu_dsa_state, &mut step_logits)
        })?;
    }
    let mut gpu_dsa_state = cpu_dsa_state.clone();
    if let Some(LayerState::Mla(cache)) = gpu_dsa_state.layers.get_mut(0) {
        if let Some(ref mut idx_cache) = cache.indexer_cache {
            let f32_keys = idx_cache.dequantize_all_f32();
            let mut f32_rebuilt = IndexerKvCache::new(MLA_DSA_HEAD_DIM as usize, KvPrecision::F32);
            for row in f32_keys.as_chunks::<{ MLA_DSA_HEAD_DIM as usize }>().0 {
                f32_rebuilt.push(row);
            }
            *idx_cache = f32_rebuilt;
        }
        cache.allocate_device(ctx.as_ref(), MLA_MAX_SEQ_LEN)?;
        cache.sync_to_device()?;
        cache.sync_indexer_keys_range_to_device(0, MLA_DSA_HISTORY_LEN)?;
    }

    reset_mla_q4_telemetry();
    let mut cpu_dsa_logits = vec![0.0_f32; MLA_VOCAB_SIZE];
    with_exact_f32_activations(|| {
        dsa_model.forward(&[51], &mut cpu_dsa_state, &mut cpu_dsa_logits)
    })?;

    let mut emb_dsa = vec![0.0_f32; MLA_HIDDEN_SIZE];
    dsa_model.word_embeddings.dequant_row(51, &mut emb_dsa);
    let h_dsa = ctx.storage_from(&emb_dsa).map_err(compute_err)?;
    let mut cmd_dsa = CommandStream::recording(Arc::clone(&ctx)).map_err(compute_err)?;
    dsa_model.record_forward(
        &mut cmd_dsa,
        &ForwardParams {
            kernels: &reg,
            weights: &gw_dsa,
            state: &gpu_dsa_state,
            h_buf: &h_dsa,
            arena: &arena,
            region_pool: None,
            out_logits: &out_buf,
            hidden_clip: dsa_model.hidden_clip,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        },
    )?;
    cmd_dsa.submit_and_wait().map_err(compute_err)?;
    let gpu_dsa_logits = out_buf.read().map_err(compute_err)?;
    assert_eq!(
        mla_q4_dsa_dispatches(),
        1,
        "Expected 1 DSA sparse ID_MLA_DECODE_DSA_Q4 dispatch"
    );
    let dsa_l2 = rel_l2(&gpu_dsa_logits, &cpu_dsa_logits);
    assert!(
        dsa_l2 < 5e-2,
        "DSA sparse MLA Q4 GPU decode diverged from CPU MlaAttention::forward: rel_l2={dsa_l2:.6e}"
    );
    Ok(())
}

fn build_q4_0_quant_linear(out_features: usize, in_features: usize) -> Result<QuantLinear> {
    let blocks_per_row = in_features.div_euclid(32);
    let mut raw = Vec::with_capacity(out_features * blocks_per_row * BLOCK_Q4_0_BYTES);
    for r in 0..out_features {
        for b in 0..blocks_per_row {
            let d = f16::from_f32(0.05 + f32::from(((r + b) % 7).to_le_bytes()[0]) * 0.015);
            raw.extend_from_slice(&d.to_le_bytes());
            for j in 0..16_usize {
                let lo = u8::try_from((r * 3 + b * 5 + j) % 16).map_err(compute_err)?;
                let hi = u8::try_from((r * 7 + b * 2 + j + 5) % 16).map_err(compute_err)?;
                raw.push(lo | (hi << 4));
            }
        }
    }
    let mat = Q4_0x8Matrix::from_gguf_bytes(&raw, out_features, in_features)?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Q4_0(mat)))
}

fn build_q4_k_quant_linear(out_features: usize, in_features: usize) -> Result<QuantLinear> {
    let sbs_per_row = in_features.div_euclid(QK_K);
    let mut blocks = Vec::with_capacity(out_features * sbs_per_row);
    for r in 0..out_features {
        for sb in 0..sbs_per_row {
            let d =
                f16::from_f32(0.04 + f32::from(((r + sb) % 5).to_le_bytes()[0]) * 0.01).to_bits();
            let dmin = f16::from_f32(0.01 + f32::from(((r * 2 + sb) % 3).to_le_bytes()[0]) * 0.005)
                .to_bits();
            let mut scales = [0_u8; 12];
            for (idx, s) in scales.iter_mut().enumerate() {
                *s = u8::try_from(((r + idx + sb) % 15) + 1).map_err(compute_err)?;
            }
            let mut qs = [0_u8; 128];
            for (idx, q) in qs.iter_mut().enumerate() {
                let lo = u8::try_from((r * 5 + idx) % 16).map_err(compute_err)?;
                let hi = u8::try_from((r * 11 + idx + 3) % 16).map_err(compute_err)?;
                *q = lo | (hi << 4);
            }
            blocks.push(BlockQ4_K {
                d,
                dmin,
                scales,
                qs,
            });
        }
    }
    let tiled = repack_q4_k_tile_4x8(&blocks, out_features, in_features)?;
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(
        GgufTile4x8Matrix::Q4K(tiled),
    )))
}

fn exact_dequant_matvec(proj: &QuantLinear, x_batch: &[f32], num_tokens: usize) -> Vec<f32> {
    let in_f = proj.in_features;
    let out_f = proj.out_features;
    let mut out = vec![0.0_f32; num_tokens * out_f];
    let mut row_w = vec![0.0_f32; in_f];
    for r in 0..out_f {
        proj.dequant_row(r, &mut row_w);
        for tok in 0..num_tokens {
            let x_tok = &x_batch[tok * in_f..(tok + 1) * in_f];
            let mut lanes = [0.0_f32; 8];
            let (w_chunks, w_rem) = row_w.as_chunks::<8>();
            let (x_chunks, x_rem) = x_tok.as_chunks::<8>();
            for (wc, xc) in w_chunks.iter().zip(x_chunks.iter()) {
                for l in 0..8 {
                    lanes[l] = wc[l].mul_add(xc[l], lanes[l]);
                }
            }
            let s01 = [
                lanes[0] + lanes[4],
                lanes[1] + lanes[5],
                lanes[2] + lanes[6],
                lanes[3] + lanes[7],
            ];
            let s02 = [s01[0] + s01[2], s01[1] + s01[3]];
            let mut sum = s02[0] + s02[1];
            for (&w, &xv) in w_rem.iter().zip(x_rem.iter()) {
                sum += w * xv;
            }
            out[tok * out_f + r] = sum;
        }
    }
    out
}

#[test]
fn test_spawned_thread_exact_f32_activations_and_gguf_q4_0_q4_k_tile_bypass() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    assert!(!is_exact_f32_activations_forced());

    let block40_proj = build_q4_0_quant_linear(EXACT_ACT_OUT_FEATURES, EXACT_ACT_IN_FEATURES)?;
    let super4k_proj = build_q4_k_quant_linear(EXACT_ACT_OUT_FEATURES, EXACT_ACT_IN_FEATURES)?;
    let base_aff = build_seeded_quant_linear(
        EXACT_ACT_IN_FEATURES,
        EXACT_ACT_OUT_FEATURES,
        MLA_GROUP_SIZE,
        0xE4AC_7F32,
    )?;
    let aff_tile = repack_q4_tile_4x8(&QuantizedMatrix::from_dims(
        base_aff.w_q.as_slice(),
        base_aff.scales.as_slice(),
        base_aff.biases.as_slice(),
        EXACT_ACT_OUT_FEATURES,
        EXACT_ACT_IN_FEATURES,
        MLA_GROUP_SIZE,
    ))?;
    let aff_proj = base_aff.with_repacked_tile_4x8(aff_tile);

    assert!(block40_proj.q4_0_tiles().is_some());
    assert!(super4k_proj.gguf_tiles().is_some());
    assert!(aff_proj.affine4_bf16_tiles().is_some());

    // Construct high-dynamic-range activations (1 spike per 32-element block + fine values)
    // so `Q8_1` / `Q8_K` block quantization introduces a measurable error (`~0.05..0.5`) vs exact `f32`.
    let mut x_batch = vec![0.0_f32; EXACT_ACT_BATCH_TOKENS * EXACT_ACT_IN_FEATURES];
    for (idx, slot) in x_batch.iter_mut().enumerate() {
        *slot = if idx % 32 == 0 {
            64.0_f32
        } else {
            (f32::from(((idx * 7) % 19).to_le_bytes()[0]) - 9.0) * 0.031_25
        };
    }
    let x_single = &x_batch[..EXACT_ACT_IN_FEATURES];

    let ref_block40_single = exact_dequant_matvec(&block40_proj, x_single, 1);
    let ref_block40_batch = exact_dequant_matvec(&block40_proj, &x_batch, EXACT_ACT_BATCH_TOKENS);
    let ref_super4k_single = exact_dequant_matvec(&super4k_proj, x_single, 1);
    let ref_super4k_batch = exact_dequant_matvec(&super4k_proj, &x_batch, EXACT_ACT_BATCH_TOKENS);
    let ref_aff_single = exact_dequant_matvec(&aff_proj, x_single, 1);

    let mut q8_block40_single = vec![0.0_f32; EXACT_ACT_OUT_FEATURES];
    let mut q8_super4k_single = vec![0.0_f32; EXACT_ACT_OUT_FEATURES];
    block40_proj.forward(x_single, &mut q8_block40_single);
    super4k_proj.forward(x_single, &mut q8_super4k_single);
    let q8_err_block40 = max_abs_diff(&q8_block40_single, &ref_block40_single);
    let q8_err_super4k = max_abs_diff(&q8_super4k_single, &ref_super4k_single);
    assert!(
        q8_err_block40 > 1e-3 && q8_err_super4k > 1e-3,
        "High-dynamic-range activation fixture must expose Q8_1/Q8_K rounding: q4_0={q8_err_block40}, q4_k={q8_err_super4k}"
    );

    // Enter nested `with_exact_f32_activations` and spawn OS worker threads inside it!
    with_exact_f32_activations(|| -> Result<()> {
        assert!(is_exact_f32_activations_forced());
        with_exact_f32_activations(|| {
            assert!(is_exact_f32_activations_forced());
        });
        assert!(
            is_exact_f32_activations_forced(),
            "Inner ExactF32ActivationsGuard drop must preserve outer scope"
        );

        reset_q8_act_telemetry();
        let block40_cl = block40_proj.clone();
        let super4k_cl = super4k_proj.clone();
        let aff_cl = aff_proj.clone();
        let x_batch_cl = x_batch.clone();

        let worker = std::thread::spawn(move || {
            assert!(
                is_exact_f32_activations_forced(),
                "Spawned std::thread worker must inherit process-wide exact-f32 activation scope"
            );
            assert!(block40_cl.q4_0_tiles().is_none());
            assert!(super4k_cl.gguf_tiles().is_none());
            assert!(aff_cl.affine4_bf16_tiles().is_none());

            let x_one = &x_batch_cl[..EXACT_ACT_IN_FEATURES];
            let mut out_block40_one = vec![0.0_f32; EXACT_ACT_OUT_FEATURES];
            let mut out_block40_grp =
                vec![0.0_f32; EXACT_ACT_BATCH_TOKENS * EXACT_ACT_OUT_FEATURES];
            let mut out_super4k_one = vec![0.0_f32; EXACT_ACT_OUT_FEATURES];
            let mut out_super4k_grp =
                vec![0.0_f32; EXACT_ACT_BATCH_TOKENS * EXACT_ACT_OUT_FEATURES];
            let mut out_aff_one = vec![0.0_f32; EXACT_ACT_OUT_FEATURES];

            block40_cl.forward(x_one, &mut out_block40_one);
            QuantLinear::forward_group(
                [&block40_cl],
                &x_batch_cl,
                EXACT_ACT_BATCH_TOKENS,
                [&mut out_block40_grp],
            );
            super4k_cl.forward(x_one, &mut out_super4k_one);
            QuantLinear::forward_group(
                [&super4k_cl],
                &x_batch_cl,
                EXACT_ACT_BATCH_TOKENS,
                [&mut out_super4k_grp],
            );
            aff_cl.forward(x_one, &mut out_aff_one);

            (
                out_block40_one,
                out_block40_grp,
                out_super4k_one,
                out_super4k_grp,
                out_aff_one,
            )
        });

        let (got_block40_one, got_block40_grp, got_super4k_one, got_super4k_grp, got_aff_one) =
            worker.join().map_err(|_panic| {
                Error::Compute("spawned exact-f32 test thread panicked".to_owned())
            })?;

        assert_eq!(
            q8_act_dot_invocations(),
            0,
            "Zero Q8_1 / Q8_K integer dot invocations permitted inside with_exact_f32_activations"
        );
        assert!(rel_l2(&got_block40_one, &ref_block40_single) <= EXACT_ACT_REL_L2_TOL);
        assert!(rel_l2(&got_block40_grp, &ref_block40_batch) <= EXACT_ACT_REL_L2_TOL);
        assert!(rel_l2(&got_super4k_one, &ref_super4k_single) <= EXACT_ACT_REL_L2_TOL);
        assert!(rel_l2(&got_super4k_grp, &ref_super4k_batch) <= EXACT_ACT_REL_L2_TOL);
        assert!(rel_l2(&got_aff_one, &ref_aff_single) <= EXACT_ACT_REL_L2_TOL);
        Ok(())
    })?;

    assert!(
        !is_exact_f32_activations_forced(),
        "Outer ExactF32ActivationsGuard drop must restore exact-f32 flag to false"
    );
    assert!(block40_proj.q4_0_tiles().is_some());
    assert!(super4k_proj.gguf_tiles().is_some());
    assert!(aff_proj.affine4_bf16_tiles().is_some());
    Ok(())
}
