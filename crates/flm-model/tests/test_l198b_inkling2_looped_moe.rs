// verification-level: V0
//! Gate R integration test suite for `Track L198.B` (`thinkingmachines/Inkling-2-Mini` &
//! `sensenova/SenseNova-Loop-9B` looped transformer runtime + native `FLMIKV1` KV cartridges).

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, error::Error};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionKind, SparseCentroidMode, SparseKvMode, SparseKvPolicy,
    policy::wht_kv4_words_for_elements,
};
use flm_model::{
    ArchError, Architecture, Confidence, Detection, TensorNamer, TensorRole, WeightPart,
    arch::inkling::{
        ARCH_ID_INKLING2_LOOP, ARCH_ID_SENSENOVA_LOOP, AttnResConfig, GGUF_ARCH_INKLING2_LOOP,
        GGUF_ARCH_SENSENOVA_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE, GGUF_KEY_BLOCK_COUNT,
        GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH, GGUF_KEY_EXPERT_COUNT,
        GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
        GGUF_KEY_EXPERT_WEIGHTS_SCALE, GGUF_KEY_FEED_FORWARD_LENGTH,
        GGUF_KEY_FINAL_LOGIT_SOFTCAPPING, GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_HEAD_COUNT,
        GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOG_SCALE_ALPHA,
        GGUF_KEY_LOG_SCALE_FLOOR, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END, GGUF_KEY_LOOP_GATE_RANK,
        GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING, GGUF_KEY_QK_CLIP, GGUF_KEY_RELATIVE_CLIP,
        GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
        GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_SITU_BETA,
        GGUF_KEY_SITU_LINEAR_BETA, GGUF_KEY_SLIDING_WINDOW, GGUF_KEY_VOCAB_SIZE, INKLING_NAMER,
        InklingControllerTarget, InklingExtraTensorRole, InklingLoopArch, InklingLoopConfig,
        LoopSchedule, SENSENOVA_LOOP_NAMER, SenseNovaLoopArch, SenseNovaLoopConfig,
        SenseNovaLoopExtraRole,
    },
    modules::{
        looped_core::{
            AttnResDepthHistory, AttnResWeights, CartridgeExportMetadata, CausalShortConv1d,
            DynamicRelPosBias, InterPassGate, InterPassGateBank, LoopedCoreRunner, LoopedKvBank,
            LoopedModelWeights, PhysicalLayerWeights, RouterKind, ShortConvRingState,
            SoftcappedSwigluMoeWeights, export_looped_kv_to_cartridge, log_pos_temperature_scale,
            softcap, softcapped_swiglu,
        },
        sparse_kv::{
            BOS_SINK_STRIP_TOKENS, CARTRIDGE_HEADER_BYTES, CARTRIDGE_MAGIC,
            COLD_PAGE_ALIGNMENT_BYTES, CartridgeEligibilityError, CartridgeGlobalLayer,
            FlmKvCartridge, check_cartridge_eligibility, strip_bos_sink_rows,
        },
    },
};
use flm_safetensors::{GgufMetadataValue, SliceSource};

type TestResult = Result<(), Box<dyn Error>>;

const LIVE_INKLING2_MINI_CONFIG_JSON: &str = r#"{
  "dtype": "bfloat16", "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop", "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_loop_text", "model_max_length": 1048576, "torch_dtype": "bfloat16",
    "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
    "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
    "d_rel": 16, "rel_extent": 1024, "q_bias": false, "o_bias": false,
    "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
    "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "sconv_kernel_size": 4, "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
    "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true, "n_routed_experts": 128, "num_experts_per_tok": 8,
    "n_shared_experts": 0, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": true,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
  },
  "vision_config": {
    "model_type": "inkling2_vision", "text_hidden_size": 2304, "temporal_patch_size": 2,
    "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096,
    "projector_bias": false, "hidden_size": 1024, "num_hidden_layers": 23,
    "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-05
  },
  "mtp_config": {
    "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24,
    "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9216,
    "max_position_embeddings": 1048576, "torch_dtype": "bfloat16", "q_bias": false,
    "o_bias": false, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
    "local_layer_ids": [0, 2], "sliding_window_size": 1024, "block_size": 8,
    "markov_rank": 256, "markov_head_type": "rnn_hidden", "target_layer_ids": [5, 23, 41, 48]
  },
  "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
}"#;

const LIVE_SENSENOVA_LOOP_9B_CONFIG_JSON: &str = r#"{
  "architectures": ["SenseNovaLoopForConditionalGeneration"], "attn_implementation": "sdpa",
  "bos_token_id": null, "dtype": "bfloat16", "eos_token_id": 248046, "hidden_size": 4096,
  "image_token_id": 248056, "loop_settings": {"counts": [2], "end": 28, "eval_count": 2, "start": 4},
  "model_type": "sensenova_loop", "pad_token_id": 248044, "patch_conv3d": true,
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true,
    "bos_token_id": null, "dtype": "bfloat16", "eos_token_id": 248044,
    "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu", "hidden_size": 4096,
    "initializer_range": 0.02, "intermediate_size": 12288,
    "layer_types": [
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention",
      "linear_attention","linear_attention","linear_attention","full_attention"
    ],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 524288, "mlp_only_layers": [], "model_type": "qwen3_5_text",
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
    "num_attention_heads": 16, "num_hidden_layers": 32, "num_key_value_heads": 4,
    "pad_token_id": 248044, "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
      "rope_theta": 10000000, "rope_type": "yarn", "factor": 2.0,
      "original_max_position_embeddings": 262144
    },
    "tie_word_embeddings": false, "use_cache": true, "vocab_size": 248320
  },
  "tie_word_embeddings": false, "use_cache": true, "video_token_id": 248057,
  "vision_config": {
    "deepstack_visual_indexes": [], "depth": 27, "dtype": "bfloat16",
    "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3,
    "initializer_range": 0.02, "intermediate_size": 4304, "model_type": "qwen3_5_vision",
    "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 4096,
    "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
  },
  "vision_end_token_id": 248054, "vision_start_token_id": 248053,
  "mhc": {"end": 28, "fixed_identity": false, "iterations": 20, "pre_scale": 1.0, "start": 4, "streams": 2},
  "model_name": "SenseNova-Loop-9B",
  "auto_map": {"AutoConfig": "modeling_sensenova_loop.SenseNovaLoopConfig"}
}"#;

const SYNTH_HIDDEN: usize = 32;
const SYNTH_PHYSICAL_LAYERS: usize = 4;
const SYNTH_CORE_START: usize = 1;
const SYNTH_CORE_END: usize = 3;
const SYNTH_NUM_PASSES: usize = 3;
const SYNTH_LOGICAL_LAYERS: usize = 8;
const SYNTH_VOCAB: usize = 32;
const SYNTH_Q_HEADS: usize = 4;
const SYNTH_KV_HEADS: usize = 2;
const SYNTH_HEAD_DIM: usize = 16;
const SYNTH_D_REL: usize = 4;
const SYNTH_REL_EXTENT: usize = 8;
const SYNTH_SWA_WINDOW: usize = 6;
const SYNTH_SCONV_KERNEL: usize = 4;
const SYNTH_ATTN_RES_BLOCK: usize = 2;
const SYNTH_ROUTED_EXPERTS: usize = 4;
const SYNTH_TOP_K: usize = 2;
const SYNTH_INTERMEDIATE: usize = 16;
const SYNTH_GATE_RANK: usize = 8;
const SYNTH_LOG_FLOOR: usize = 4;
const SYNTH_LOG_ALPHA: f32 = 0.25;
const SYNTH_GATE_SOFTCAP: f32 = 4.0;
const SYNTH_UP_SOFTCAP: f32 = 25.0;
const SYNTH_FINAL_SOFTCAP: f32 = 30.0;
const SYNTH_ROUTE_SCALE: f32 = 2.0;
const SYNTH_RMS_EPS: f64 = 1e-6;
const PARITY_TOL: f32 = 1e-4;
const WEIGHT_SUM_TOL: f32 = 1e-5;
const INV_U16_SCALE: f32 = 1.0 / 65_536.0;
const SEED_SYNTH_MODEL: u64 = 0x198B_0042;
const PAGE_TOKENS_TEST: usize = 16;
const MODEL_FP_A: [u8; 32] = [0xA1; 32];
const MODEL_FP_B: [u8; 32] = [0xB2; 32];
const TOK_FP_A: [u8; 32] = [0xC3; 32];
const TOK_FP_B: [u8; 32] = [0xD4; 32];
const CONTENT_HASH_A: [u8; 32] = [0xE5; 32];

fn sample_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = (rng.next() >> 48).to_le_bytes();
        let u = match bits.first_chunk::<2>() {
            Some(&pair) => f32::from(u16::from_le_bytes(pair)) * INV_U16_SCALE,
            None => 0.0,
        };
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn synthetic_config() -> Result<InklingLoopConfig, Box<dyn Error>> {
    let schedule = LoopSchedule::new(
        SYNTH_PHYSICAL_LAYERS,
        SYNTH_CORE_START,
        SYNTH_CORE_END,
        SYNTH_NUM_PASSES,
        SYNTH_GATE_RANK,
        ARCH_ID_INKLING2_LOOP,
    )?;
    assert_eq!(schedule.logical_layer_count(), SYNTH_LOGICAL_LAYERS);
    Ok(InklingLoopConfig {
        hidden_size: SYNTH_HIDDEN,
        num_physical_layers: SYNTH_PHYSICAL_LAYERS,
        vocab_size: SYNTH_VOCAB,
        unpadded_vocab_size: Some(SYNTH_VOCAB),
        max_position_embeddings: 256,
        tie_word_embeddings: false,
        num_attention_heads: SYNTH_Q_HEADS,
        num_key_value_heads: SYNTH_KV_HEADS,
        head_dim: SYNTH_HEAD_DIM,
        swa_num_attention_heads: SYNTH_Q_HEADS,
        swa_num_key_value_heads: SYNTH_KV_HEADS,
        swa_head_dim: SYNTH_HEAD_DIM,
        sliding_window_size: Some(SYNTH_SWA_WINDOW),
        local_layer_ids: vec![0, 1],
        d_rel: SYNTH_D_REL,
        rel_extent: SYNTH_REL_EXTENT,
        q_bias: false,
        o_bias: false,
        log_scaling_n_floor: SYNTH_LOG_FLOOR,
        log_scaling_alpha: SYNTH_LOG_ALPHA,
        rms_norm_eps: SYNTH_RMS_EPS,
        use_value_norm_no_gamma: true,
        qk_l2_clip_threshold: Some(12.0),
        rel_l2_clip_threshold: Some(6.0),
        final_logit_softcapping: Some(SYNTH_FINAL_SOFTCAP),
        sconv_kernel_size: SYNTH_SCONV_KERNEL,
        attn_res: AttnResConfig {
            enabled: true,
            layers_per_block: SYNTH_ATTN_RES_BLOCK,
            normalize_values: true,
        },
        n_routed_experts: SYNTH_ROUTED_EXPERTS,
        num_experts_per_tok: SYNTH_TOP_K,
        n_shared_experts: 0,
        intermediate_size: SYNTH_INTERMEDIATE,
        mlp_gate_softcap: Some(SYNTH_GATE_SOFTCAP),
        mlp_up_softcap: Some(SYNTH_UP_SOFTCAP),
        route_scale: SYNTH_ROUTE_SCALE,
        use_gate_bias: true,
        schedule,
    })
}

fn build_synthetic_runner(seed: u64) -> Result<LoopedCoreRunner, Box<dyn Error>> {
    let config = synthetic_config()?;
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let q_dim = SYNTH_Q_HEADS * SYNTH_HEAD_DIM;
    let kv_dim = SYNTH_KV_HEADS * SYNTH_HEAD_DIM;
    let mut physical_layers = Vec::with_capacity(SYNTH_PHYSICAL_LAYERS);
    for _ in 0..SYNTH_PHYSICAL_LAYERS {
        physical_layers.push(PhysicalLayerWeights {
            q_heads: SYNTH_Q_HEADS,
            kv_heads: SYNTH_KV_HEADS,
            head_dim: SYNTH_HEAD_DIM,
            attn_norm: vec![1.0; SYNTH_HIDDEN],
            q_proj: sample_vec(&mut rng, q_dim * SYNTH_HIDDEN, 0.25),
            k_proj: sample_vec(&mut rng, kv_dim * SYNTH_HIDDEN, 0.25),
            v_proj: sample_vec(&mut rng, kv_dim * SYNTH_HIDDEN, 0.25),
            o_proj: sample_vec(&mut rng, SYNTH_HIDDEN * q_dim, 0.25),
            gate_attn_proj: Some(sample_vec(&mut rng, q_dim * SYNTH_HIDDEN, 0.2)),
            rel_bias: DynamicRelPosBias::new(
                SYNTH_Q_HEADS,
                SYNTH_HIDDEN,
                SYNTH_D_REL,
                SYNTH_REL_EXTENT,
                config.rel_l2_clip_threshold,
                sample_vec(&mut rng, SYNTH_Q_HEADS * SYNTH_D_REL * SYNTH_HIDDEN, 0.25),
                sample_vec(
                    &mut rng,
                    SYNTH_Q_HEADS * (SYNTH_REL_EXTENT + 1) * SYNTH_D_REL,
                    0.20,
                ),
            )?,
            k_sconv: CausalShortConv1d::new(
                kv_dim,
                SYNTH_SCONV_KERNEL,
                sample_vec(&mut rng, kv_dim * SYNTH_SCONV_KERNEL, 0.35),
                None,
            )?,
            v_sconv: CausalShortConv1d::new(
                kv_dim,
                SYNTH_SCONV_KERNEL,
                sample_vec(&mut rng, kv_dim * SYNTH_SCONV_KERNEL, 0.35),
                None,
            )?,
            attn_sink_logits: Some(sample_vec(&mut rng, SYNTH_Q_HEADS, 0.4)),
            mlp_norm: vec![1.0; SYNTH_HIDDEN],
            moe: SoftcappedSwigluMoeWeights {
                hidden_size: SYNTH_HIDDEN,
                intermediate_size: SYNTH_INTERMEDIATE,
                n_routed_experts: SYNTH_ROUTED_EXPERTS,
                top_k: SYNTH_TOP_K,
                router_kind: RouterKind::SigmoidTopK {
                    route_scale: SYNTH_ROUTE_SCALE,
                    norm_topk: true,
                },
                gate_softcap: Some(SYNTH_GATE_SOFTCAP),
                up_softcap: Some(SYNTH_UP_SOFTCAP),
                router_weight: sample_vec(&mut rng, SYNTH_ROUTED_EXPERTS * SYNTH_HIDDEN, 0.3),
                router_bias: Some(sample_vec(&mut rng, SYNTH_ROUTED_EXPERTS, 0.1)),
                gate_weights: sample_vec(
                    &mut rng,
                    SYNTH_ROUTED_EXPERTS * SYNTH_INTERMEDIATE * SYNTH_HIDDEN,
                    0.22,
                ),
                up_weights: sample_vec(
                    &mut rng,
                    SYNTH_ROUTED_EXPERTS * SYNTH_INTERMEDIATE * SYNTH_HIDDEN,
                    0.22,
                ),
                down_weights: sample_vec(
                    &mut rng,
                    SYNTH_ROUTED_EXPERTS * SYNTH_HIDDEN * SYNTH_INTERMEDIATE,
                    0.22,
                ),
            },
        });
    }
    let mut gates = Vec::with_capacity(SYNTH_NUM_PASSES);
    for _ in 0..SYNTH_NUM_PASSES {
        gates.push(InterPassGate::new(
            SYNTH_HIDDEN,
            SYNTH_GATE_RANK,
            sample_vec(&mut rng, SYNTH_GATE_RANK * SYNTH_HIDDEN * 2, 0.3),
            Some(sample_vec(&mut rng, SYNTH_GATE_RANK, 0.1)),
            sample_vec(&mut rng, SYNTH_HIDDEN * SYNTH_GATE_RANK, 0.3),
            Some(sample_vec(&mut rng, SYNTH_HIDDEN, 0.1)),
        )?);
    }
    let attn_res_weights = AttnResWeights::new(
        SYNTH_HIDDEN,
        SYNTH_LOGICAL_LAYERS,
        sample_vec(&mut rng, SYNTH_LOGICAL_LAYERS * SYNTH_HIDDEN, 0.3),
        sample_vec(&mut rng, SYNTH_LOGICAL_LAYERS * SYNTH_HIDDEN, 0.3),
        sample_vec(&mut rng, SYNTH_HIDDEN, 0.3),
    )?;
    Ok(LoopedCoreRunner::new(LoopedModelWeights {
        config,
        embed: sample_vec(&mut rng, SYNTH_VOCAB * SYNTH_HIDDEN, 0.5),
        embed_norm: Some(vec![1.0; SYNTH_HIDDEN]),
        physical_layers,
        inter_pass_gates: InterPassGateBank::new(SYNTH_HIDDEN, SYNTH_GATE_RANK, gates)?,
        attn_res_weights: Some(attn_res_weights),
        final_norm: vec![1.0; SYNTH_HIDDEN],
        lm_head: sample_vec(&mut rng, SYNTH_VOCAB * SYNTH_HIDDEN, 0.25),
    })?)
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "slice lengths differ");
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

const fn sparse_test_policy(centroids: SparseCentroidMode) -> SparseKvPolicy {
    SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        page_tokens: Some(PAGE_TOKENS_TEST),
        top_k_pages: Some(2),
        recent_window: PAGE_TOKENS_TEST,
        anchor_tokens: PAGE_TOKENS_TEST,
        centroids,
        hot_budget_bytes: None,
    }
}

fn live_inkling_gguf_metadata() -> BTreeMap<String, GgufMetadataValue> {
    let entries: [(&str, GgufMetadataValue); 32] = [
        (
            GGUF_KEY_GENERAL_ARCHITECTURE,
            GgufMetadataValue::String(GGUF_ARCH_INKLING2_LOOP.to_owned()),
        ),
        (GGUF_KEY_BLOCK_COUNT, GgufMetadataValue::U32(24)),
        (GGUF_KEY_CONTEXT_LENGTH, GgufMetadataValue::U32(1_048_576)),
        (GGUF_KEY_EMBEDDING_LENGTH, GgufMetadataValue::U32(2_304)),
        (GGUF_KEY_VOCAB_SIZE, GgufMetadataValue::U32(201_024)),
        (GGUF_KEY_FEED_FORWARD_LENGTH, GgufMetadataValue::U32(1_152)),
        (
            GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH,
            GgufMetadataValue::U32(1_152),
        ),
        (GGUF_KEY_EXPERT_COUNT, GgufMetadataValue::U32(128)),
        (GGUF_KEY_EXPERT_USED_COUNT, GgufMetadataValue::U32(8)),
        (GGUF_KEY_EXPERT_WEIGHTS_SCALE, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_HEAD_COUNT, GgufMetadataValue::U32(24)),
        (GGUF_KEY_HEAD_COUNT_KV, GgufMetadataValue::U32(8)),
        (GGUF_KEY_KEY_LENGTH, GgufMetadataValue::U32(128)),
        (GGUF_KEY_RMS_EPSILON, GgufMetadataValue::F32(1e-6)),
        (GGUF_KEY_LOOP_COUNT, GgufMetadataValue::U32(3)),
        (GGUF_KEY_LOOP_START, GgufMetadataValue::U32(6)),
        (GGUF_KEY_LOOP_END, GgufMetadataValue::U32(18)),
        (GGUF_KEY_LOOP_GATE_RANK, GgufMetadataValue::U32(64)),
        (GGUF_KEY_LOOP_VARYING, GgufMetadataValue::Bool(false)),
        (GGUF_KEY_ROPE_DIMENSION_COUNT, GgufMetadataValue::U32(0)),
        (GGUF_KEY_SLIDING_WINDOW, GgufMetadataValue::U32(1_024)),
        (GGUF_KEY_SHORTCONV_L_CACHE, GgufMetadataValue::U32(4)),
        (GGUF_KEY_SITU_BETA, GgufMetadataValue::F32(4.0)),
        (GGUF_KEY_SITU_LINEAR_BETA, GgufMetadataValue::F32(25.0)),
        (GGUF_KEY_ATTN_RES_BLOCK_SIZE, GgufMetadataValue::U32(6)),
        (
            GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
            GgufMetadataValue::F32(30.0),
        ),
        (GGUF_KEY_RELATIVE_LENGTH, GgufMetadataValue::U32(16)),
        (GGUF_KEY_RELATIVE_EXTENT, GgufMetadataValue::U32(1_024)),
        (GGUF_KEY_QK_CLIP, GgufMetadataValue::F32(22.627_417)),
        (GGUF_KEY_RELATIVE_CLIP, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_LOG_SCALE_FLOOR, GgufMetadataValue::U32(8_192)),
        (GGUF_KEY_LOG_SCALE_ALPHA, GgufMetadataValue::F32(0.1)),
    ];
    let mut map = BTreeMap::new();
    for (key, val) in entries {
        assert!(map.insert(key.to_owned(), val).is_none());
    }
    map
}

#[test]
fn test_live_inkling2_mini_config_gguf_namer_and_cartridge_eligibility() -> TestResult {
    let val: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert_eq!(InklingLoopArch.id(), ARCH_ID_INKLING2_LOOP);
    assert_eq!(InklingLoopArch.gguf_arch(), GGUF_ARCH_INKLING2_LOOP);
    assert_eq!(
        InklingLoopArch.detect(&val),
        Detection::Claim(Confidence::Exact)
    );

    let cfg = InklingLoopConfig::from_config_json(&val)?;
    assert_eq!(cfg.num_physical_layers, 24);
    assert_eq!(cfg.schedule.prelude_layers, 6);
    assert_eq!(cfg.schedule.core_range(), 6..18);
    assert_eq!(cfg.schedule.num_passes, 3);
    assert_eq!(cfg.schedule.coda_layers, 6);
    assert_eq!(cfg.schedule.gate_rank, 64);
    assert_eq!(cfg.logical_layer_count(), 48);
    assert_eq!((cfg.n_routed_experts, cfg.num_experts_per_tok), (128, 8));
    assert_eq!(
        (cfg.d_rel, cfg.rel_extent, cfg.sconv_kernel_size),
        (16, 1_024, 4)
    );
    assert_eq!(cfg.log_scaling_n_floor, 8_192);
    assert!(cfg.attn_res.enabled && cfg.attn_res.layers_per_block == 6);
    assert_eq!(
        (
            cfg.mlp_gate_softcap,
            cfg.mlp_up_softcap,
            cfg.final_logit_softcapping
        ),
        (Some(4.0), Some(25.0), Some(30.0))
    );

    let spec = InklingLoopArch.spec(&val)?;
    assert_eq!(spec.dims.num_hidden_layers, 48);
    let layout = check_cartridge_eligibility(&spec)?;
    assert_eq!(
        layout.global_layer_indices,
        vec![5, 11, 17, 23, 29, 35, 41, 47]
    );
    assert_eq!(
        (layout.swa_layer_indices.len(), layout.max_swa_window),
        (40, 1_024)
    );

    let gguf_cfg = InklingLoopConfig::from_gguf_metadata(&live_inkling_gguf_metadata())?;
    assert_eq!(gguf_cfg.schedule, cfg.schedule);
    assert_eq!(gguf_cfg.local_layer_ids, cfg.local_layer_ids);
    assert_eq!(
        (gguf_cfg.mlp_gate_softcap, gguf_cfg.mlp_up_softcap),
        (Some(4.0), Some(25.0))
    );

    assert_eq!(
        INKLING_NAMER
            .name(TensorRole::TokenEmbedding, WeightPart::Weight)
            .map(|t| t.0),
        Some("model.llm.embed.weight".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .name(TensorRole::GqaQProj(6), WeightPart::Weight)
            .map(|t| t.0),
        Some("model.llm.layers.6.attn.wq_du.weight".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .name(TensorRole::MoeExpertsGateProj(6), WeightPart::Scales)
            .map(|t| t.0),
        Some("model.llm.layers.6.mlp.experts.w13_weight_scale".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .extra_name(InklingExtraTensorRole::ControllerDown {
                layer: 6,
                target: InklingControllerTarget::Attn
            })
            .as_str(),
        "model.llm.layers.6.controllers.attn.down_weight"
    );
    assert_eq!(
        INKLING_NAMER
            .gguf_name(TensorRole::MoeExpertsGateProj(6), WeightPart::Scales)
            .map(|t| t.0),
        Some("blk.6.ffn_gate_up_exps.scale".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .gguf_name(TensorRole::MoeExpertBias(6), WeightPart::Biases)
            .map(|t| t.0),
        Some("blk.6.exp_probs_b.bias".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .gguf_extra_name(InklingExtraTensorRole::ControllerDown {
                layer: 6,
                target: InklingControllerTarget::Attn
            })
            .map(|t| t.0),
        Some("blk.6.loop_q_ctrl_down.weight".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .gguf_extra_name(InklingExtraTensorRole::CrossPassQueries(6))
            .map(|t| t.0),
        Some("blk.6.loop_msg_query.weight".to_owned())
    );
    assert_eq!(
        INKLING_NAMER
            .gguf_extra_name(InklingExtraTensorRole::AttnResOutputQuery)
            .map(|t| t.0),
        Some("output_res_query.weight".to_owned())
    );
    Ok(())
}

#[test]
fn test_live_sensenova_loop_9b_config_and_honest_cartridge_rejection() -> TestResult {
    let val: serde_json::Value = serde_json::from_str(LIVE_SENSENOVA_LOOP_9B_CONFIG_JSON)?;
    assert_eq!(SenseNovaLoopArch.id(), ARCH_ID_SENSENOVA_LOOP);
    assert_eq!(SenseNovaLoopArch.gguf_arch(), GGUF_ARCH_SENSENOVA_LOOP);
    assert_eq!(
        SenseNovaLoopArch.detect(&val),
        Detection::Claim(Confidence::Exact)
    );
    let cfg = SenseNovaLoopConfig::from_config_json(&val)?;
    assert_eq!(
        (
            cfg.num_physical_layers,
            cfg.schedule.prelude_layers,
            cfg.schedule.num_passes,
            cfg.schedule.coda_layers,
            cfg.schedule.logical_layer_count()
        ),
        (32, 4, 2, 4, 56)
    );
    assert_eq!(cfg.schedule.core_range(), 4..28);
    assert_eq!(
        cfg.mhc.map(|m| (m.start, m.end, m.streams)),
        Some((4, 28, 2))
    );
    assert_eq!(
        SENSENOVA_LOOP_NAMER
            .extra_name(SenseNovaLoopExtraRole::LoopGateLogits, WeightPart::Weight)
            .map(|t| t.0),
        Some("model.language_model.loop_gate.logits".to_owned())
    );
    let spec = SenseNovaLoopArch.spec(&val)?;
    assert_eq!(spec.dims.num_hidden_layers, 32);
    assert_eq!(spec.layers.len(), 32);
    let lm = spec
        .quirks
        .looped_model()
        .ok_or("missing looped_model quirk")?;
    assert_eq!(
        lm.prelude_layers + (lm.core_end - lm.core_start) * lm.num_loop_steps + lm.coda_layers,
        56
    );
    assert_eq!(
        check_cartridge_eligibility(&spec),
        Err(CartridgeEligibilityError::RecurrentLayerPresent {
            layer_idx: 0,
            kind: AttentionKind::Kda
        })
    );
    Ok(())
}

#[test]
fn test_rejects_unknown_and_unsupported_config_keys_loudly() -> TestResult {
    let mut bad_top: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert!(
        bad_top
            .as_object_mut()
            .ok_or("root")?
            .insert("mystery_top_flag".to_owned(), serde_json::Value::Bool(true))
            .is_none()
    );
    assert!(
        matches!(InklingLoopConfig::from_config_json(&bad_top), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "mystery_top_flag")
    );

    let mut bad_text: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert!(
        bad_text
            .get_mut("text_config")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or("text")?
            .insert("unknown_text_knob".to_owned(), serde_json::Value::from(7))
            .is_none()
    );
    assert!(
        matches!(InklingLoopConfig::from_config_json(&bad_text), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "unknown_text_knob")
    );

    let mut bad_loop: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert!(
        bad_loop
            .get_mut("text_config")
            .and_then(|t| t.get_mut("loop_config"))
            .and_then(serde_json::Value::as_object_mut)
            .ok_or("loop")?
            .insert("extra_loop_key".to_owned(), serde_json::Value::from(1))
            .is_none()
    );
    assert!(
        matches!(InklingLoopConfig::from_config_json(&bad_loop), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "extra_loop_key")
    );

    let mut varloop: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert!(
        varloop
            .get_mut("text_config")
            .and_then(|t| t.get_mut("loop_config"))
            .and_then(serde_json::Value::as_object_mut)
            .ok_or("loop")?
            .insert("is_varloop".to_owned(), serde_json::Value::Bool(true))
            .is_some()
    );
    assert!(
        matches!(InklingLoopConfig::from_config_json(&varloop), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "is_varloop")
    );

    let mut zero_passes: serde_json::Value = serde_json::from_str(LIVE_INKLING2_MINI_CONFIG_JSON)?;
    assert!(
        zero_passes
            .get_mut("text_config")
            .and_then(|t| t.get_mut("loop_config"))
            .and_then(serde_json::Value::as_object_mut)
            .ok_or("loop")?
            .insert("num_passes".to_owned(), serde_json::Value::from(0))
            .is_some()
    );
    assert!(
        matches!(InklingLoopConfig::from_config_json(&zero_passes), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "num_passes")
    );

    let mut bad_gguf_vary = live_inkling_gguf_metadata();
    assert!(
        bad_gguf_vary
            .insert(
                GGUF_KEY_LOOP_VARYING.to_owned(),
                GgufMetadataValue::Bool(true)
            )
            .is_some()
    );
    assert!(
        matches!(InklingLoopConfig::from_gguf_metadata(&bad_gguf_vary), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == GGUF_KEY_LOOP_VARYING)
    );

    let mut bad_gguf_rope = live_inkling_gguf_metadata();
    assert!(
        bad_gguf_rope
            .insert(
                GGUF_KEY_ROPE_DIMENSION_COUNT.to_owned(),
                GgufMetadataValue::U32(64)
            )
            .is_some()
    );
    assert!(
        matches!(InklingLoopConfig::from_gguf_metadata(&bad_gguf_rope), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == GGUF_KEY_ROPE_DIMENSION_COUNT)
    );

    let mut bad_sn: serde_json::Value = serde_json::from_str(LIVE_SENSENOVA_LOOP_9B_CONFIG_JSON)?;
    assert!(
        bad_sn
            .as_object_mut()
            .ok_or("root")?
            .insert("unrecognized_sn_key".to_owned(), serde_json::Value::from(9))
            .is_none()
    );
    assert!(
        matches!(SenseNovaLoopConfig::from_config_json(&bad_sn), Err(ArchError::UnsupportedFeature { ref feature, .. }) if feature == "unrecognized_sn_key")
    );
    Ok(())
}

#[test]
fn test_primitives_log_pos_rel_bias_sconv_attn_res_gate_and_softcap() -> TestResult {
    assert!((log_pos_temperature_scale(1, 8_192, 0.1)? - 1.0).abs() <= WEIGHT_SUM_TOL);
    assert!((log_pos_temperature_scale(8_192, 8_192, 0.1)? - 1.0).abs() <= WEIGHT_SUM_TOL);
    let s_hi = log_pos_temperature_scale(65_536, 8_192, 0.1)?;
    assert!((s_hi - (1.0 + 0.1 * (8.0f32).ln())).abs() <= WEIGHT_SUM_TOL);
    assert!(log_pos_temperature_scale(1_048_576, 8_192, 0.1)? > s_hi);
    assert!(log_pos_temperature_scale(10, 0, 0.1).is_err());

    let mut rng = RomuDuoJrRand::with_seed(0x5177);
    let rel_bias = DynamicRelPosBias::new(
        2,
        8,
        4,
        5,
        Some(3.0),
        sample_vec(&mut rng, 64, 0.8),
        sample_vec(&mut rng, 48, 0.5),
    )?;
    let mut rel_q = vec![0.0f32; 8];
    rel_bias.project_query_rel_into(&sample_vec(&mut rng, 8, 2.0), &mut rel_q)?;
    assert_eq!(
        rel_bias.bias_for_positions(&rel_q, 0, 10, 7)?.to_bits(),
        rel_bias
            .bias_for_positions(&rel_q, 0, 1_010, 1_007)?
            .to_bits()
    );
    assert_eq!(
        rel_bias.bias_for_positions(&rel_q, 1, 20, 15)?.to_bits(),
        rel_bias.bias_for_positions(&rel_q, 1, 200, 1)?.to_bits()
    );
    assert!(rel_bias.bias_for_positions(&rel_q, 0, 5, 6).is_err());

    let conv = CausalShortConv1d::new(
        6,
        4,
        sample_vec(&mut rng, 24, 0.5),
        Some(sample_vec(&mut rng, 6, 0.1)),
    )?;
    let seq = sample_vec(&mut rng, 54, 1.0);
    let (mut st_b, mut st_s) = (
        ShortConvRingState::new(6, 4)?,
        ShortConvRingState::new(6, 4)?,
    );
    let (mut out_b, mut out_s) = (vec![0.0f32; 54], vec![0.0f32; 54]);
    conv.forward_sequence(&mut st_b, &seq, 9, &mut out_b)?;
    for tok in 0..9 {
        let range = tok * 6..(tok + 1) * 6;
        conv.step_token(
            &mut st_s,
            seq.get(range.clone()).ok_or("seq")?,
            out_s.get_mut(range).ok_or("out")?,
        )?;
    }
    assert!(max_abs_diff(&out_b, &out_s) <= 0.0);
    assert_eq!(
        st_b.chronological_snapshot()?,
        st_s.chronological_snapshot()?
    );

    let mut hist = AttnResDepthHistory::new(
        AttnResConfig {
            enabled: true,
            layers_per_block: 2,
            normalize_values: true,
        },
        1e-6,
        &sample_vec(&mut rng, 8, 1.0),
    )?;
    for _ in 0..5 {
        hist.accumulate_delta(&sample_vec(&mut rng, 8, 0.6))?;
        hist.finish_logical_layer();
    }
    let weights = hist.compute_depth_weights(&sample_vec(&mut rng, 8, 0.9))?;
    assert_eq!(weights.len(), hist.candidate_count());
    assert!(weights.iter().all(|&w| w > 0.0 && w.is_finite()));
    let sum: f32 = weights.iter().sum();
    assert!((sum - 1.0).abs() <= WEIGHT_SUM_TOL, "sum={sum}");

    let pos_big = softcap(1_000.0, SYNTH_GATE_SOFTCAP)?;
    let neg_big = softcap(-1_000.0, SYNTH_GATE_SOFTCAP)?;
    assert!(pos_big <= SYNTH_GATE_SOFTCAP && pos_big > SYNTH_GATE_SOFTCAP - PARITY_TOL);
    assert!((-SYNTH_GATE_SOFTCAP..-SYNTH_GATE_SOFTCAP + PARITY_TOL).contains(&neg_big));
    let sw = softcapped_swiglu(500.0, 500.0, Some(4.0), Some(25.0))?;
    assert!(sw.is_finite() && sw > 0.0 && sw < 100.0);
    assert!(softcap(1.0, 0.0).is_err());

    let gate = InterPassGate::new(
        8,
        4,
        sample_vec(&mut rng, 64, 0.4),
        None,
        sample_vec(&mut rng, 32, 0.4),
        None,
    )?;
    let (mut r_scr, mut g_out) = (vec![0.0f32; 4], vec![0.0f32; 8]);
    gate.compute_gate_into(
        &sample_vec(&mut rng, 8, 1.0),
        &sample_vec(&mut rng, 8, 1.0),
        &mut r_scr,
        &mut g_out,
    )?;
    assert!(g_out.iter().all(|&g| g > 0.0 && g < 1.0));
    Ok(())
}

#[test]
fn test_synthetic_inkling2_prefill_vs_decode_parity_and_pass_kv_isolation() -> TestResult {
    let runner = build_synthetic_runner(SEED_SYNTH_MODEL)?;
    let tokens: [u32; 11] = [1, 5, 9, 2, 14, 7, 3, 18, 22, 4, 11];

    let mut state_single = runner.new_f32_state()?;
    let logits_single = runner.prefill_tokens(&tokens, &mut state_single)?;

    let mut state_chunked = runner.new_f32_state()?;
    let mut logits_chunked = Vec::with_capacity(logits_single.len());
    for range in [0..4, 4..7, 7..11] {
        logits_chunked.extend_from_slice(
            &runner.prefill_tokens(tokens.get(range).ok_or("chunk")?, &mut state_chunked)?,
        );
    }

    let mut state_step = runner.new_f32_state()?;
    let mut logits_step = Vec::with_capacity(logits_single.len());
    for &tok in &tokens {
        logits_step.extend_from_slice(&runner.step_token(tok, &mut state_step)?);
    }

    assert!(max_abs_diff(&logits_single, &logits_step) < PARITY_TOL);
    assert!(max_abs_diff(&logits_chunked, &logits_step) < PARITY_TOL);
    assert_eq!(
        (
            state_single.position,
            state_chunked.position,
            state_step.position
        ),
        (11, 11, 11)
    );
    assert_eq!(state_single.snapshot_sconv()?, state_step.snapshot_sconv()?);
    assert_eq!(
        state_chunked.snapshot_sconv()?,
        state_step.snapshot_sconv()?
    );

    let LoopedKvBank::F32(ref bank) = state_step.kv_bank else {
        return Err("expected F32 KV bank".into());
    };
    assert_eq!(bank.logical_layer_count(), SYNTH_LOGICAL_LAYERS);
    for phys in SYNTH_CORE_START..SYNTH_CORE_END {
        let l0 = runner
            .config()
            .schedule
            .logical_index_for_core(phys, 0)
            .ok_or("l0")?;
        let l1 = runner
            .config()
            .schedule
            .logical_index_for_core(phys, 1)
            .ok_or("l1")?;
        let l2 = runner
            .config()
            .schedule
            .logical_index_for_core(phys, 2)
            .ok_or("l2")?;
        let (k0, k1, k2) = (
            bank.layer(l0)?.keys(),
            bank.layer(l1)?.keys(),
            bank.layer(l2)?.keys(),
        );
        assert!(
            max_abs_diff(k0, k1) > 1e-3
                && max_abs_diff(k1, k2) > 1e-3
                && max_abs_diff(k0, k2) > 1e-3
        );
    }
    Ok(())
}

#[test]
fn test_flmikv1_cartridge_encode_mount_and_continue_decode_zero_double_quant() -> TestResult {
    let runner = build_synthetic_runner(SEED_SYNTH_MODEL + 1)?;
    let spec = runner
        .config()
        .to_model_spec(&serde_json::json!({ "dtype": "bfloat16" }))?;
    let layout = check_cartridge_eligibility(&spec)?;
    assert_eq!(layout.global_layer_indices, vec![2, 4, 6, 7]);
    assert_eq!(layout.swa_layer_indices, vec![0, 1, 3, 5]);

    let policy = sparse_test_policy(SparseCentroidMode::Enabled);
    let prefix_tokens: Vec<u32> = (0..20u32).map(|i| (i * 5 + 3) % 32).collect();
    let mut live_state = runner.new_wht_kv4_state(policy)?;
    let prefix_logits = runner.prefill_tokens(&prefix_tokens, &mut live_state)?;
    assert_eq!(prefix_logits.len(), prefix_tokens.len() * SYNTH_VOCAB);
    let sconv_snap = live_state.snapshot_sconv()?;

    let cartridge = match live_state.kv_bank {
        LoopedKvBank::WhtKv4(ref mut bank) => export_looped_kv_to_cartridge(
            &spec,
            bank,
            CartridgeExportMetadata {
                model_fingerprint: MODEL_FP_A,
                tokenizer_fingerprint: TOK_FP_A,
                content_hash: CONTENT_HASH_A,
                bos_strip_tokens: 0,
            },
        )?,
        LoopedKvBank::F32(_) => return Err("expected WhtKv4 bank".into()),
    };
    let bytes = cartridge.to_aligned_bytes()?;
    assert_eq!(bytes.len() % COLD_PAGE_ALIGNMENT_BYTES, 0);
    assert_eq!(bytes.get(0..8), Some(CARTRIDGE_MAGIC.as_slice()));
    for flip_pos in [0usize, 8, 200, CARTRIDGE_HEADER_BYTES + 24, bytes.len() - 1] {
        let mut tampered = bytes.clone();
        *tampered.get_mut(flip_pos).ok_or("flip OOB")? ^= 0x01;
        assert!(FlmKvCartridge::from_aligned_bytes(&tampered).is_err());
    }
    let mut tampered_fp_bytes = bytes.clone();
    *tampered_fp_bytes.get_mut(12).ok_or("fp flip OOB")? ^= 0x01;
    let tampered_fp = FlmKvCartridge::from_aligned_bytes(&tampered_fp_bytes)?;
    let mut fp_check_state = runner.new_wht_kv4_state(policy)?;
    let fp_tamper_res = runner.mount_cartridge_into_state(
        &spec,
        &tampered_fp,
        &MODEL_FP_A,
        &TOK_FP_A,
        Some(&sconv_snap),
        &mut fp_check_state,
    );
    assert!(
        matches!(fp_tamper_res, Err(ref err) if !err.to_string().is_empty()),
        "expected tampered fingerprint rejection, got {fp_tamper_res:?}"
    );
    let decoded = FlmKvCartridge::from_byte_source(&SliceSource::new(bytes))?;
    assert_eq!(decoded, cartridge);

    let mut bad_state = runner.new_wht_kv4_state(policy)?;
    let bad_model_res = runner.mount_cartridge_into_state(
        &spec,
        &decoded,
        &MODEL_FP_B,
        &TOK_FP_A,
        Some(&sconv_snap),
        &mut bad_state,
    );
    assert!(
        matches!(bad_model_res, Err(ref err) if !err.to_string().is_empty()),
        "expected model fingerprint mismatch rejection, got {bad_model_res:?}"
    );
    let bad_tok_res = runner.mount_cartridge_into_state(
        &spec,
        &decoded,
        &MODEL_FP_A,
        &TOK_FP_B,
        Some(&sconv_snap),
        &mut bad_state,
    );
    assert!(
        matches!(bad_tok_res, Err(ref err) if !err.to_string().is_empty()),
        "expected tokenizer fingerprint mismatch rejection, got {bad_tok_res:?}"
    );
    assert_eq!(bad_state.position, 0);

    let mut mounted_state = runner.new_wht_kv4_state(policy)?;
    let receipt = runner.mount_cartridge_into_state(
        &spec,
        &decoded,
        &MODEL_FP_A,
        &TOK_FP_A,
        Some(&sconv_snap),
        &mut mounted_state,
    )?;
    assert_eq!(
        (
            receipt.global_receipt.mounted_global_layers,
            receipt.mounted_swa_layers,
            receipt.global_receipt.mounted_tokens
        ),
        (4, 4, 20)
    );
    if let LoopedKvBank::WhtKv4(ref mounted_bank) = mounted_state.kv_bank {
        for expected_g in &cartridge.global_layers {
            let sp = mounted_bank
                .global_sparse_index(usize::try_from(expected_g.layer_idx)?)
                .ok_or("global")?;
            assert_eq!(&CartridgeGlobalLayer::from_sparse_index(sp)?, expected_g);
        }
        for expected_s in &cartridge.swa_layers {
            let ring = mounted_bank
                .swa_ring(usize::try_from(expected_s.layer_idx)?)
                .ok_or("swa")?;
            assert_eq!(ring.k_kv4_words(), expected_s.k_kv4_words.as_slice());
            assert_eq!(ring.v_kv4_words(), expected_s.v_kv4_words.as_slice());
        }
    }
    for next_tok in [19u32, 8, 27] {
        let live_logits = runner.step_token(next_tok, &mut live_state)?;
        let mounted_logits = runner.step_token(next_tok, &mut mounted_state)?;
        assert_eq!(
            live_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            mounted_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    // BOS-sink stripping (`BOS_SINK_STRIP_TOKENS = 8`, unaligned to `page_tokens = 16`).
    let bos_tokens: Vec<u32> = (0..u32::try_from(BOS_SINK_STRIP_TOKENS + 18)?)
        .map(|i| (i * 7 + 1) % 32)
        .collect();
    let no_centroid = sparse_test_policy(SparseCentroidMode::Disabled);
    let mut bos_state = runner.new_wht_kv4_state(no_centroid)?;
    assert_eq!(
        runner.prefill_tokens(&bos_tokens, &mut bos_state)?.len(),
        bos_tokens.len() * SYNTH_VOCAB
    );
    let bos_snap = bos_state.snapshot_sconv()?;
    let (stripped_cart, expected_l2_k) = match bos_state.kv_bank {
        LoopedKvBank::WhtKv4(ref mut bank) => {
            bank.seal_all_open_pages()?;
            let full_l2 =
                CartridgeGlobalLayer::from_sparse_index(bank.global_sparse_index(2).ok_or("l2")?)?;
            let flat_k: Vec<u32> = full_l2
                .pages
                .iter()
                .flat_map(|p| p.k_kv4_words.iter().copied())
                .collect();
            let stride = SYNTH_KV_HEADS * wht_kv4_words_for_elements(SYNTH_HEAD_DIM);
            let exp_k = strip_bos_sink_rows(&flat_k, stride, BOS_SINK_STRIP_TOKENS)?.to_vec();
            let cart = export_looped_kv_to_cartridge(
                &spec,
                bank,
                CartridgeExportMetadata {
                    model_fingerprint: MODEL_FP_A,
                    tokenizer_fingerprint: TOK_FP_A,
                    content_hash: CONTENT_HASH_A,
                    bos_strip_tokens: BOS_SINK_STRIP_TOKENS,
                },
            )?;
            (cart, exp_k)
        }
        LoopedKvBank::F32(_) => return Err("expected WhtKv4".into()),
    };
    assert_eq!(
        (
            stripped_cart.total_tokens,
            stripped_cart.bos_stripped_tokens
        ),
        (18, u32::try_from(BOS_SINK_STRIP_TOKENS)?)
    );
    let reloaded = FlmKvCartridge::from_aligned_bytes(&stripped_cart.to_aligned_bytes()?)?;
    let mut remounted = runner.new_wht_kv4_state(no_centroid)?;
    let stripped_receipt = runner.mount_cartridge_into_state(
        &spec,
        &reloaded,
        &MODEL_FP_A,
        &TOK_FP_A,
        Some(&bos_snap),
        &mut remounted,
    )?;
    assert_eq!(stripped_receipt.global_receipt.mounted_tokens, 18);
    if let LoopedKvBank::WhtKv4(ref bank) = remounted.kv_bank {
        let mounted_l2 =
            CartridgeGlobalLayer::from_sparse_index(bank.global_sparse_index(2).ok_or("l2")?)?;
        let got_k: Vec<u32> = mounted_l2
            .pages
            .iter()
            .flat_map(|p| p.k_kv4_words.iter().copied())
            .collect();
        assert_eq!(got_k, expected_l2_k);
    }
    let continued = runner.step_token(13, &mut remounted)?;
    assert_eq!((continued.len(), remounted.position), (SYNTH_VOCAB, 19));
    assert!(continued.iter().all(|v| v.is_finite()));
    Ok(())
}
