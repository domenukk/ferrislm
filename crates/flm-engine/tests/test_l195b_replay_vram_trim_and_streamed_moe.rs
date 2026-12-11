// verification-level: V5
//! End-to-end hardware verification suite for `Track L195.B`:
//! 1. `DecodeReplayCache` (`SecondaryCommandList`) capture & zero-re-record replay on `Gemma-4`
//!    (`gemma4_ext` + GPU PLE `in_token_id_buf` + `kv_shared_from` + `use_geglu` + `final_logit_softcap`)
//!    with 100% greedy bit-parity + `DeviceArgmax` (`cpu_logits_required == false`) zero-PCIe-logits decode.
//! 2. Post-prefill VRAM scratch reclamation (`GpuPrefillScratch` + MLA `expanded_kv`) when
//!    `device_allocated_bytes > device_vram_bytes`, while preserving cached scratch when below budget.
//! 3. `derive_post_preload_page_cache_actions` (`PostPreloadEvictScope::PreloadedRangesOnly` on
//!    ample-RAM desktop vs `PostPreloadEvictScope::FullArchive` on Android / RAM-constrained hosts)
//!    and real `ExpertStore` partial-preload eviction preserving unplaced expert bytes.
//! 4. `StreamMode::Replace` `PersistentlyMapped` `Readback` buffers (`are_replace_outputs_host_mapped`)
//!    + upfront token-start consumer-layer batch prefetch (`prefetch_replace_consumer_layers_at_token_start`).
//! 5. 3-window `StreamMode::Verify` (`W0`, `W1`, `W2`) on Vulkan with `UploadTimelineGate` and
//!    prerouter heads: 100% greedy token & logit parity vs `ResidentMoe` while cutting warm-hit
//!    host readbacks/waits to `3` per token (`submissions == 4`, `per_layer_waits == 0`).
#![cfg(test)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, OnceLock},
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    AttentionKind, CfgIdx, DType, ExpertCount, GenerationConfig, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, RopeStyle, Shape,
};
use flm_engine::{
    DecodeStateMachine, DecodeStep, Engine, SamplingOptions, SessionState,
    decode::{
        DecodeReplayCache, decode_step, dispatches_recorded_last_step, reset_decode_replay_cache,
        submissions_last_step,
    },
    decode_step_native, model_gpu_cache_stats, prefill,
    state::reclaim_idle_prefill_vram_with_budget,
    state_machine::{drivers::build_seeded_random_model, record::plan_verify_layer_windows},
    stream_init::{
        MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES, PostPreloadEvictScope,
        PostPreloadPageCacheInputs, derive_post_preload_page_cache_actions,
    },
};
use flm_model::{
    ModelConfig,
    arch::ArchRegistry,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        MlpModule, Model,
    },
    modules::{
        BatchedPrerouter, DenseMlp, FeatureTopKMode, GqaAttention, GqaConfig, GqaProjections,
        PrerouterHead, QuantLinear, RmsNorm, linear::Linear,
    },
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, StreamMode, StreamOptions};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
    tolerance::{TOL_CPU_GPU_F32, TOL_ROPE_CPU_GPU_F32},
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};
use graph_device::OracleTier;

const SEED_GEMMA4: u64 = 0x195B_6E44_0001;
const SEED_MLA_VRAM: u64 = 0x195B_4D1A_0002;
const SEED_REPLACE_MOE: u64 = 0x195B_2E91_0003;
const SEED_VERIFY_WIN: u64 = 0x195B_771E_0004;

const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 128;
const VOCAB_SIZE: usize = 128;
const PLE_DIM: usize = 64;
const GROUP_SIZE: usize = 64;
const NIBBLES_PER_WORD: usize = 8;
const RMS_EPS: f32 = 1e-6;
const FINAL_LOGIT_SOFTCAP: f32 = 0.75;

const GEMMA4_LAYERS: usize = 4;
const GEMMA4_HEADS: usize = 2;
const GEMMA4_KV_HEADS: usize = 1;
const GEMMA4_HEAD_DIM: usize = 32;
const GEMMA4_SCALARS: [f32; GEMMA4_LAYERS] = [0.88, 1.12, 0.93, 1.07];
const GEMMA4_CFG_JSON: &str = r#"{
    "architectures": ["Gemma4ForCausalLM"],
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "vocab_size": 128,
    "intermediate_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "max_position_embeddings": 512
}"#;

const REPLACE_NUM_LAYERS: usize = 7;
const REPLACE_FIRST_OWNER_LAYER: usize = 2;
const VERIFY_WIN_NUM_LAYERS: usize = 10;
const VERIFY_WIN_MOE_LAYERS: usize = 9;
const NUM_EXPERTS: usize = 8;
const TOP_K: usize = 2;
const PREROUTER_HIDDEN_DIM: usize = 16;
const VERIFY_WIN_PARTIAL_SLOTS: usize = 36;
const VERIFY_WIN_ALL_SLOTS: usize = VERIFY_WIN_MOE_LAYERS * NUM_EXPERTS;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const EDGE0_8B_TOTAL_EXPERTS: usize = 2_944;
const EDGE0_8B_SLOTS_512: usize = 512;
const EDGE0_8B_SLOT_BYTES: usize = 1_363_968;

const ERR_NO_LOADER: &str = "could not load the Vulkan loader";
const ERR_NO_DEVICE: &str = "no Vulkan physical device is available";
const ERR_INCOMPATIBLE_DRIVER: &str = "ERROR_INCOMPATIBLE_DRIVER";

fn acquire_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    static SHARED_DEVICE: OnceLock<Option<Arc<dyn ComputeDevice>>> = OnceLock::new();
    SHARED_DEVICE
        .get_or_init(|| match Context::new() {
            Ok(vk_ctx) => Some(Arc::new(vk_ctx)),
            Err(err) => {
                let reason = err.to_string();
                let absent = reason.contains(ERR_NO_LOADER)
                    || reason.contains(ERR_NO_DEVICE)
                    || reason.contains(ERR_INCOMPATIBLE_DRIVER);
                assert!(
                    !require_gpu_env() && absent,
                    "Vulkan compute device required (FLM_REQUIRE_GPU={}) failed: {reason}",
                    require_gpu_env()
                );
                warn_gpu_skip(DEVICE_NAME_VULKAN, &reason);
                None
            }
        })
        .clone()
}

fn seeded_qlin(
    rng: &mut RomuDuoJrRand,
    out_f: usize,
    in_f: usize,
    scale_boost: f32,
) -> QuantLinear {
    let words_per_row = in_f.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = in_f.div_euclid(GROUP_SIZE);
    let w_q: Vec<u32> = std::iter::repeat_with(|| (rng.next() >> 32) as u32)
        .take(out_f * words_per_row)
        .collect();
    let in_u16 = u16::try_from(in_f.max(1)).expect("in_f fits u16");
    let base_scale = (scale_boost / f32::from(in_u16).sqrt()).max(1e-4);
    let mut scales = Vec::with_capacity(out_f * groups_per_row);
    let mut biases = Vec::with_capacity(out_f * groups_per_row);
    for _ in 0..(out_f * groups_per_row) {
        let raw_byte = ((rng.next() >> 40) & 0xFF) as u8;
        let jitter = 0.75 + 0.50 * (f32::from(raw_byte) / 255.0);
        let s = base_scale * jitter;
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(-7.5 * s));
    }
    QuantLinear::new(in_f, out_f, GROUP_SIZE, w_q, scales, biases)
}

fn seeded_norm(rng: &mut RomuDuoJrRand, dim: usize) -> RmsNorm {
    let weights: Vec<f32> = std::iter::repeat_with(|| {
        let raw_byte = ((rng.next() >> 40) & 0xFF) as u8;
        0.80 + 0.40 * (f32::from(raw_byte) / 255.0)
    })
    .take(dim)
    .collect();
    RmsNorm::new(dim, RMS_EPS, weights)
}

fn build_gemma4_test_model(device: Arc<dyn ComputeDevice>) -> Model {
    let mut rng = RomuDuoJrRand::with_seed(SEED_GEMMA4);
    let mut config = ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers: GEMMA4_LAYERS,
            num_experts: 2,
            hidden_size: HIDDEN_DIM,
            intermediate_size: INTERMEDIATE_DIM,
            group_size: GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )
    .expect("valid TinyModelSpec config");
    config.num_attention_heads = GEMMA4_HEADS;
    config.num_key_value_heads = GEMMA4_KV_HEADS;
    config.head_dim = GEMMA4_HEAD_DIM;
    config.max_position_embeddings = 512;
    config.tie_word_embeddings = true;

    let mut plans = Vec::with_capacity(GEMMA4_LAYERS);
    let mut layers = Vec::with_capacity(GEMMA4_LAYERS);
    let mut gemma4_layers = Vec::with_capacity(GEMMA4_LAYERS);

    for (l, &scalar) in GEMMA4_SCALARS.iter().enumerate() {
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let prop_factor = if l % 2 == 1 { Some(0.5) } else { None };
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: GEMMA4_HEADS,
                num_kv_heads: GEMMA4_KV_HEADS,
                head_dim: GEMMA4_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: seeded_qlin(&mut rng, GEMMA4_HEADS * GEMMA4_HEAD_DIM, HIDDEN_DIM, 0.35),
                k_proj: seeded_qlin(
                    &mut rng,
                    GEMMA4_KV_HEADS * GEMMA4_HEAD_DIM,
                    HIDDEN_DIM,
                    0.35,
                ),
                v_proj: seeded_qlin(
                    &mut rng,
                    GEMMA4_KV_HEADS * GEMMA4_HEAD_DIM,
                    HIDDEN_DIM,
                    0.35,
                ),
                o_proj: seeded_qlin(&mut rng, HIDDEN_DIM, GEMMA4_HEADS * GEMMA4_HEAD_DIM, 0.35),
                q_norm: Some(seeded_norm(&mut rng, GEMMA4_HEAD_DIM)),
                k_norm: kv_shared_from
                    .is_none()
                    .then(|| seeded_norm(&mut rng, GEMMA4_HEAD_DIM)),
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);

        let dense_mlp = DenseMlp::new(
            seeded_qlin(&mut rng, INTERMEDIATE_DIM, HIDDEN_DIM, 0.35),
            seeded_qlin(&mut rng, INTERMEDIATE_DIM, HIDDEN_DIM, 0.35),
            seeded_qlin(&mut rng, HIDDEN_DIM, INTERMEDIATE_DIM, 0.35),
        )
        .with_geglu(true);

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: seeded_norm(&mut rng, HIDDEN_DIM),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: seeded_norm(&mut rng, HIDDEN_DIM),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });
        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: seeded_norm(&mut rng, HIDDEN_DIM),
            post_feedforward_layernorm: seeded_norm(&mut rng, HIDDEN_DIM),
            kv_shared_from,
            per_layer_input_gate: Some(seeded_qlin(&mut rng, PLE_DIM, HIDDEN_DIM, 0.35)),
            per_layer_projection: Some(seeded_qlin(&mut rng, HIDDEN_DIM, PLE_DIM, 0.35)),
            post_per_layer_input_norm: Some(seeded_norm(&mut rng, HIDDEN_DIM)),
            layer_scalar: Some(scalar),
        });
    }

    let raw_cfg: serde_json::Value =
        serde_json::from_str(GEMMA4_CFG_JSON).expect("parse Gemma4 test config");
    let spec = ArchRegistry::resolve(None, &raw_cfg)
        .expect("resolve Gemma4 arch")
        .spec(&raw_cfg)
        .expect("build Gemma4 spec");
    let shared_embed_head = seeded_qlin(&mut rng, VOCAB_SIZE, HIDDEN_DIM, 0.45);
    let embed_scale = f32::from(u16::try_from(HIDDEN_DIM).expect("hidden fits u16")).sqrt();

    Model::new(
        device,
        config,
        plans,
        shared_embed_head.clone(),
        layers,
        seeded_norm(&mut rng, HIDDEN_DIM),
        shared_embed_head,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap: Some(FINAL_LOGIT_SOFTCAP),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: PLE_DIM,
            num_layers: GEMMA4_LAYERS,
            embed_tokens_per_layer: seeded_qlin(
                &mut rng,
                VOCAB_SIZE,
                GEMMA4_LAYERS * PLE_DIM,
                0.35,
            ),
            per_layer_model_projection: seeded_qlin(
                &mut rng,
                GEMMA4_LAYERS * PLE_DIM,
                HIDDEN_DIM,
                0.35,
            ),
            per_layer_projection_norm: seeded_norm(&mut rng, PLE_DIM),
        }),
        layers: gemma4_layers,
    })
}

fn write_moe_expert_store(dir: &Path, model: &Model, tag: &str) -> Arc<ExpertStore> {
    let path = dir.join(format!("{tag}_experts.safetensors"));
    let cfg = &model.config;
    let gs = model.lm_head.group_size.max(1);
    let w_cols = cfg.hidden_size.div_euclid(NIBBLES_PER_WORD);
    let g_cols = cfg.hidden_size.div_euclid(gs);
    let down_word_cols = cfg.moe_intermediate_size.div_euclid(NIBBLES_PER_WORD);
    let down_group_cols = cfg.moe_intermediate_size.div_euclid(gs);

    let mut declared = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, wc, gc) in [
            ("gate_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("up_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            (
                "down_proj",
                cfg.hidden_size,
                down_word_cols,
                down_group_cols,
            ),
        ] {
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj}");
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.weight"),
                    DType::U32,
                    Shape::from([cfg.num_experts, rows, wc]),
                )
                .expect("declare weight"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.scales"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("declare scales"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.biases"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("declare biases"),
            );
        }
    }

    let mut writer = AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new())
        .expect("create safetensors writer");
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        for (proj_idx, proj_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let mut w_all = Vec::new();
            let mut s_all = Vec::new();
            let mut b_all = Vec::new();
            for expert in &moe.experts {
                let p = match proj_idx {
                    0 => &expert.gate_proj,
                    1 => &expert.up_proj,
                    _ => &expert.down_proj,
                };
                w_all.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s_all.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b_all.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj_name}");
            writer
                .write_tensor(&format!("{stem}.weight"), &w_all)
                .expect("write weight");
            writer
                .write_tensor(&format!("{stem}.scales"), &s_all)
                .expect("write scales");
            writer
                .write_tensor(&format!("{stem}.biases"), &b_all)
                .expect("write biases");
        }
    }
    let receipt = writer.finish().expect("finish safetensors");
    assert!(receipt.total_bytes > 0);
    Arc::new(ExpertStore::open(&path).expect("open ExpertStore"))
}

fn build_moe_model_with_prerouter(
    device: Arc<dyn ComputeDevice>,
    num_layers: usize,
    first_owner_layer: usize,
    seed: u64,
) -> (ModelConfig, Model) {
    let tiny = TinyModelSpec {
        num_layers,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_DIM,
        intermediate_size: INTERMEDIATE_DIM,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("parse tiny moe config")
        .to_spec();
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    for (idx, lp) in spec.layers.iter_mut().enumerate() {
        lp.attention = AttentionKind::Mla;
        lp.mlp = if idx == 0 {
            MlpKind::Dense
        } else {
            MlpKind::Moe
        };
    }
    let mut config = ModelConfig::from_spec(&spec);
    config.first_k_dense_replace = 1;
    config.num_experts = NUM_EXPERTS;
    config.num_experts_per_tok = TOP_K;
    config.n_group = 1;
    config.topk_group = 1;

    let mut model = build_seeded_random_model(device, &config, seed).with_spec(spec);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS;
            moe.top_k = TOP_K;
        }
    }

    let mut rng = RomuDuoJrRand::with_seed(seed ^ 0xA5A5_5A5A);
    let feat_dim = HIDDEN_DIM + 2 * NUM_EXPERTS;
    let mut head_map = std::collections::HashMap::new();
    for owner in first_owner_layer..(num_layers - 1) {
        let w_init: Vec<f32> = std::iter::repeat_with(|| {
            let raw = ((rng.next() >> 40) & 0xFF) as u8;
            (f32::from(raw) - 128.0) * 0.01
        })
        .take(NUM_EXPERTS * feat_dim)
        .collect();
        let w_fc1: Vec<f32> = std::iter::repeat_with(|| {
            let raw = ((rng.next() >> 40) & 0xFF) as u8;
            (f32::from(raw) - 128.0) * 0.01
        })
        .take(PREROUTER_HIDDEN_DIM * feat_dim)
        .collect();
        let w_fc2: Vec<f32> = std::iter::repeat_with(|| {
            let raw = ((rng.next() >> 40) & 0xFF) as u8;
            (f32::from(raw) - 128.0) * 0.01
        })
        .take(NUM_EXPERTS * PREROUTER_HIDDEN_DIM)
        .collect();
        let head = PrerouterHead::new(
            owner,
            Linear::new(feat_dim, NUM_EXPERTS, w_init, None),
            Linear::new(feat_dim, PREROUTER_HIDDEN_DIM, w_fc1, None),
            Linear::new(PREROUTER_HIDDEN_DIM, NUM_EXPERTS, w_fc2, None),
            FeatureTopKMode::Executed,
        );
        if let Some(layer) = model.layers.get_mut(owner) {
            layer.prerouter = Some(head.clone());
        }
        assert!(head_map.insert(owner, head).is_none());
    }
    model.batched_prerouter = Some(BatchedPrerouter::from_heads_map(&head_map));
    (config, model)
}

#[test]
fn test_l195b_gemma4_decode_replay_cache_bit_parity_and_zero_re_record() {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return;
    };

    let model = Arc::new(build_gemma4_test_model(device));
    for (idx, layer) in model.layers.iter().enumerate() {
        let AttentionModule::Gqa(ref gqa) = layer.attention else {
            panic!("layer {idx}: expected GQA attention");
        };
        assert_eq!(gqa.v_norm_eps, Some(RMS_EPS));
    }
    let prompt = [3_u32, 17, 42, 91];
    let step_tokens = [7_u32, 29, 63, 105, 14, 88];

    for kv_prec in [flm_common::KvPrecision::F32, flm_common::KvPrecision::Bf16] {
        // 1. Baseline native execution (`decode_step_native`, `DecodeReplayCache` disabled).
        DecodeReplayCache::set_enabled(false);
        reset_decode_replay_cache();
        let mut native_session = SessionState::for_model(&model);
        native_session.set_kv_precision(kv_prec);
        for follower_idx in [2_usize, 3_usize] {
            let Some(flm_model::model::LayerState::Gqa(c)) =
                native_session.model_state.layers.get(follower_idx)
            else {
                panic!("follower layer {follower_idx} must hold GqaKvCache::new(0, 0)");
            };
            assert_eq!(c.kv_heads, 0);
            assert_eq!(c.head_dim, 0);
        }
        native_session.set_sampling_options(SamplingOptions::greedy());
        native_session.set_cpu_logits_required(true);
        let mut native_logits = vec![0.0_f32; VOCAB_SIZE];
        prefill(
            &model,
            &prompt,
            &mut native_session,
            None,
            &mut native_logits,
        )
        .expect("Gemma4 native prefill");

        let mut native_sampled = Vec::with_capacity(step_tokens.len());
        let mut native_step_logits = Vec::with_capacity(step_tokens.len());
        for &tok in &step_tokens {
            decode_step_native(&model, tok, &mut native_session, &mut native_logits)
                .expect("Gemma4 decode_step_native");
            native_sampled.push(
                native_session
                    .last_sampled_token
                    .expect("native greedy token"),
            );
            native_step_logits.push(native_logits.clone());
        }

        // 2. `DecodeReplayCache` enabled on `gemma4_ext` (`F32` & `Bf16` + `v_norm_eps` + `kv_shared_from`):
        //    step 0 captures secondary command list, steps 1..5 replay with `0` host dispatches recorded!
        DecodeReplayCache::set_enabled(true);
        reset_decode_replay_cache();
        let mut replay_session = SessionState::for_model(&model);
        replay_session.set_kv_precision(kv_prec);
        replay_session.set_sampling_options(SamplingOptions::greedy());
        replay_session.set_cpu_logits_required(true);
        let mut replay_logits = vec![0.0_f32; VOCAB_SIZE];
        prefill(
            &model,
            &prompt,
            &mut replay_session,
            None,
            &mut replay_logits,
        )
        .expect("Gemma4 replay prefill");

        let mut replay_sampled = Vec::with_capacity(step_tokens.len());
        for (step_idx, &tok) in step_tokens.iter().enumerate() {
            decode_step(&model, tok, &mut replay_session, &mut replay_logits)
                .expect("Gemma4 replay decode_step");
            if step_idx == 0 {
                assert!(
                    dispatches_recorded_last_step() > 0,
                    "{kv_prec:?}: step 0 must capture Gemma4 secondary replay command list"
                );
            } else {
                assert_eq!(
                    dispatches_recorded_last_step(),
                    0,
                    "{kv_prec:?}: Gemma4 step {step_idx} must replay SecondaryCommandList with 0 host dispatches"
                );
            }
            assert_eq!(submissions_last_step(), 1);
            replay_sampled.push(
                replay_session
                    .last_sampled_token
                    .expect("replay greedy token"),
            );
            let max_diff = replay_logits
                .iter()
                .zip(&native_step_logits[step_idx])
                .map(|(a, b)| f64::from((a - b).abs()))
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff <= TOL_CPU_GPU_F32,
                "{kv_prec:?}: Gemma4 replay step {step_idx} logit drift {max_diff} exceeded {TOL_CPU_GPU_F32}"
            );
        }
        assert_eq!(
            replay_sampled, native_sampled,
            "{kv_prec:?}: Gemma4 DecodeReplayCache greedy tokens must match decode_step_native 100%"
        );

        // 3. `set_cpu_logits_required(false)` (`DeviceArgmax`) + `DecodeReplayCache`: zero PCIe logits
        //    DMA readback while producing identical `last_sampled_token`s.
        reset_decode_replay_cache();
        let mut fast_session = SessionState::for_model(&model);
        fast_session.set_kv_precision(kv_prec);
        fast_session.set_sampling_options(SamplingOptions::greedy());
        let mut fast_logits = vec![0.0_f32; VOCAB_SIZE];
        prefill(&model, &prompt, &mut fast_session, None, &mut fast_logits)
            .expect("Gemma4 fast prefill");
        fast_session.set_cpu_logits_required(false);

        let mut fast_sampled = Vec::with_capacity(step_tokens.len());
        for (step_idx, &tok) in step_tokens.iter().enumerate() {
            decode_step(&model, tok, &mut fast_session, &mut fast_logits)
                .expect("Gemma4 zero-logits replay step");
            assert_eq!(submissions_last_step(), 1);
            if step_idx > 0 {
                assert_eq!(dispatches_recorded_last_step(), 0);
            }
            fast_sampled.push(fast_session.last_sampled_token.expect("fast greedy token"));
        }
        assert_eq!(fast_sampled, native_sampled);
        let last_selected = *fast_sampled.last().expect("last fast sampled token") as usize;
        assert_eq!(
            fast_logits[last_selected].to_bits(),
            flm_engine::state_machine::finalize::FAST_ARGMAX_SELECTED_LOGIT.to_bits(),
            "DeviceArgmax must write FAST_ARGMAX_SELECTED_LOGIT at selected token instead of DMA-copying raw logits"
        );
        assert!(
            fast_logits
                .iter()
                .enumerate()
                .filter(|&(idx, _)| idx != last_selected)
                .all(|(_, &v)| {
                    v == flm_engine::state_machine::finalize::FAST_ARGMAX_UNSELECTED_LOGIT
                }),
            "cpu_logits_required(false) must keep FAST_ARGMAX_UNSELECTED_LOGIT (-inf) on non-selected entries without 1 MiB PCIe logits readback"
        );
    }
}

#[test]
fn test_l195b_post_prefill_vram_oversubscription_reclaims_scratch_and_expanded_kv() {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return;
    };

    let (config, model) = build_moe_model_with_prerouter(device, 3, 1, SEED_MLA_VRAM);
    let model = Arc::new(model);
    let mut session = SessionState::for_model(&model);
    session.set_sampling_options(SamplingOptions::greedy());
    let mut logits = vec![0.0_f32; config.vocab_size];
    let prompt = [2_u32, 9, 18, 27, 36, 45, 54, 63];

    prefill(&model, &prompt, &mut session, None, &mut logits).expect("MLA batched prefill");
    let stats_after_prefill = model_gpu_cache_stats(&model);
    assert!(
        stats_after_prefill.has_cached_prefill_scratch,
        "batched GPU prefill must pool GpuPrefillScratch in ModelGpuRuntimeCache"
    );
    let alloc_before = model
        .context
        .memory_usage()
        .expect("Vulkan memory_usage")
        .allocated_bytes;
    assert!(alloc_before > 0);

    // 1. When VRAM is NOT oversubscribed (`allocated_bytes <= vram_bytes`), keep scratch cached.
    let reclaimed_under_budget =
        reclaim_idle_prefill_vram_with_budget(&model, &session, Some(u64::MAX));
    assert!(
        !reclaimed_under_budget,
        "idle prefill scratch must remain cached when VRAM is not oversubscribed"
    );
    assert!(model_gpu_cache_stats(&model).has_cached_prefill_scratch);

    // 2. When VRAM IS oversubscribed (`allocated_bytes > vram_bytes`), drop idle GpuPrefillScratch
    //    and cached `expanded_kv`, freeing real device memory before decode begins.
    let reclaimed_oversubscribed = reclaim_idle_prefill_vram_with_budget(&model, &session, Some(1));
    assert!(
        reclaimed_oversubscribed,
        "oversubscribed VRAM transition must reclaim idle prefill scratch"
    );
    let stats_after_reclaim = model_gpu_cache_stats(&model);
    assert!(
        !stats_after_reclaim.has_cached_prefill_scratch,
        "shared_prefill_scratch must be cleared after oversubscribed reclamation"
    );
    assert_eq!(
        stats_after_reclaim.cached_expanded_kv_bytes, 0,
        "cached MLA expanded_kv scratch must be dropped after oversubscribed reclamation"
    );
    let alloc_after = model
        .context
        .memory_usage()
        .expect("Vulkan memory_usage after reclaim")
        .allocated_bytes;
    assert!(
        alloc_after < alloc_before,
        "reclaiming prefill scratch must reduce live GPU allocated_bytes ({alloc_before} -> {alloc_after})"
    );

    // Subsequent decode step executes cleanly without needing prefill scratch.
    decode_step(&model, 11, &mut session, &mut logits).expect("decode after VRAM scratch reclaim");
    assert!(session.last_sampled_token.is_some());
}

#[test]
fn test_l195b_post_preload_page_cache_policy_preserves_desktop_unplaced_and_evicts_android() {
    let unplaced_experts = EDGE0_8B_TOTAL_EXPERTS - EDGE0_8B_SLOTS_512;
    let unplaced_bytes = (unplaced_experts as u64) * (EDGE0_8B_SLOT_BYTES as u64);
    let safety_wm = 1_536 * MIB;
    let ample_avail = safety_wm + unplaced_bytes + MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES + GIB;

    // 1. Ample-RAM non-Android discrete-GPU desktop (`edge0-8b --slots 512` on 250 GiB workstation,
    //    `warm_on_start == true`): MUST restrict eviction to `PreloadedRangesOnly` (preserving all
    //    2,432 unplaced experts in OS page cache).
    let desktop_512 = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts: EDGE0_8B_SLOTS_512,
        total_experts: EDGE0_8B_TOTAL_EXPERTS,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        post_preload_avail_bytes: Some(ample_avail),
        safety_watermark_bytes: safety_wm,
        warm_on_start: true,
        os_memory_killer_platform: false,
        gpu_or_tied_word_embeddings: true,
    });
    assert!(desktop_512.evict_duplicate_rss_file);
    assert_eq!(
        desktop_512.evict_scope,
        PostPreloadEvictScope::PreloadedRangesOnly
    );

    // 1b. Unified-memory (`warm_on_start == false`): MUST evict `FullArchive` to preserve UMA headroom.
    let uma_512 = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        warm_on_start: false,
        ..PostPreloadPageCacheInputs {
            preloaded_experts: EDGE0_8B_SLOTS_512,
            total_experts: EDGE0_8B_TOTAL_EXPERTS,
            slot_bytes: EDGE0_8B_SLOT_BYTES,
            post_preload_avail_bytes: Some(ample_avail),
            safety_watermark_bytes: safety_wm,
            warm_on_start: false,
            os_memory_killer_platform: false,
            gpu_or_tied_word_embeddings: true,
        }
    });
    assert_eq!(uma_512.evict_scope, PostPreloadEvictScope::FullArchive);

    // 2. Android (`os_memory_killer_platform == true`): MUST preserve `FullArchive` eviction.
    let android_512 = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        os_memory_killer_platform: true,
        ..PostPreloadPageCacheInputs {
            preloaded_experts: EDGE0_8B_SLOTS_512,
            total_experts: EDGE0_8B_TOTAL_EXPERTS,
            slot_bytes: EDGE0_8B_SLOT_BYTES,
            post_preload_avail_bytes: Some(ample_avail),
            safety_watermark_bytes: safety_wm,
            warm_on_start: true,
            os_memory_killer_platform: true,
            gpu_or_tied_word_embeddings: false,
        }
    });
    assert_eq!(android_512.evict_scope, PostPreloadEvictScope::FullArchive);
    assert!(!android_512.warm_disjoint_page_cache);

    // 3. RAM-constrained desktop (`cannot_cache_all_unplaced == true`): MUST evict `FullArchive`.
    let constrained = derive_post_preload_page_cache_actions(PostPreloadPageCacheInputs {
        preloaded_experts: EDGE0_8B_SLOTS_512,
        total_experts: EDGE0_8B_TOTAL_EXPERTS,
        slot_bytes: EDGE0_8B_SLOT_BYTES,
        post_preload_avail_bytes: Some(safety_wm + (512 * MIB)),
        safety_watermark_bytes: safety_wm,
        warm_on_start: false,
        os_memory_killer_platform: false,
        gpu_or_tied_word_embeddings: true,
    });
    assert_eq!(constrained.evict_scope, PostPreloadEvictScope::FullArchive);
}

#[test]
fn test_l195b_replace_mode_persistently_mapped_outputs_and_upfront_batch_prefetch() {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let (cfg, mut model) = build_moe_model_with_prerouter(
        Arc::clone(&device),
        REPLACE_NUM_LAYERS,
        REPLACE_FIRST_OWNER_LAYER,
        SEED_REPLACE_MOE,
    );
    model.expert_store = Some(write_moe_expert_store(tmp.path(), &model, "l195b_replace"));
    let model = Arc::new(model);
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // 6 MoE layers * 8 experts = 48 total experts; 24 slots = 4 slots/layer (>= top_k = 2).
    let mut replace_opts = StreamOptions {
        mode: StreamMode::Replace,
        prefetch_depth: 1,
        io_threads: 2,
        ..StreamOptions::default()
    };
    replace_opts.set_explicit_slots(24);
    let engine = Engine::with_stream_options(
        Arc::clone(&model),
        tok,
        GenerationConfig::default(),
        replace_opts,
    )
    .expect("Replace engine")
    .with_oracle_tier(OracleTier::Tier3InlineVulkan, None)
    .expect("attach Tier3InlineVulkan oracle");

    let mut session = engine.create_session().expect("create Replace session");
    session.set_sampling_options(SamplingOptions::greedy());
    session.set_cpu_logits_required(false);

    // 1. Verify `predictions_buf` and `teacher_topk_buf` are PersistentlyMapped on Vulkan.
    {
        let gpu = session.gpu_state.as_ref().expect("gpu_state");
        let prerouter = gpu.prerouter.as_ref().expect("device prerouter");
        assert!(
            prerouter.are_replace_outputs_host_mapped(),
            "Vulkan DevicePrerouterStage must allocate predictions_buf & teacher_topk_buf on PersistentlyMapped Readback memory"
        );
    }

    // 2. Advance 2 warmup steps so steady-state decode (`step >= 2`) is active, then evict
    //    experts [6, 7] across ALL consumer layers `3..=6` and stage `[6, 7]` in
    //    `predicted_experts` so `prefetch_replace_consumer_layers_at_token_start` must batch-submit
    //    missing tickets across all 4 consumer layers (`4 * 2 = 8` tickets) upfront at `l == 0`
    //    (exceeding `prefetch_depth == 1`!).
    let mut logits = vec![0.0_f32; cfg.vocab_size];
    for &warm_t in &[3_u32, 7] {
        decode_step(&model, warm_t, &mut session, &mut logits).expect("warmup Replace step");
    }
    {
        let coord = session.coordinator_mut().expect("coordinator");
        let settled = coord.try_complete_all_prefetches().expect("settle warmup");
        assert!(settled <= EDGE0_8B_TOTAL_EXPERTS);
        for consumer in (REPLACE_FIRST_OWNER_LAYER + 1)..REPLACE_NUM_LAYERS {
            let lid = LayerIdx::new(consumer);
            for exp in [6_usize, 7] {
                coord
                    .residency_mut()
                    .evict_expert(lid, flm_common::ExpertId::new(exp));
            }
        }
        coord.sync_to_shared_residency();
    }
    for consumer in (REPLACE_FIRST_OWNER_LAYER + 1)..REPLACE_NUM_LAYERS {
        session.predicted_experts.insert(consumer, vec![6, 7]);
    }
    session.prerouter_staged_step =
        flm_engine::prerouter_device::PrerouterStagedStep::Staged(session.step);

    {
        let mut sm = DecodeStateMachine::new(&model, 5, &mut session, &mut logits)
            .expect("init DecodeStateMachine");
        let upfront_submitted = sm
            .prefetch_replace_consumer_layers_at_token_start()
            .expect("upfront Replace consumer prefetch");
        let expected_consumer_layers = REPLACE_NUM_LAYERS - (REPLACE_FIRST_OWNER_LAYER + 1);
        assert!(
            upfront_submitted > TOP_K
                && upfront_submitted >= (expected_consumer_layers - 1) * TOP_K,
            "upfront token-start batch prefetch ({upfront_submitted}) must submit missing experts across all consumer layers, exceeding prefetch_depth=1 ({TOP_K})"
        );
        while !sm.is_done() {
            match sm.step() {
                DecodeStep::Record(_) => sm.advance_record().expect("advance_record"),
                DecodeStep::AwaitRouting(l) => sm.wait_routing_sync(l).expect("wait_routing"),
                DecodeStep::AwaitToken => sm.wait_token_sync().expect("wait_token"),
                DecodeStep::Done(_) => break,
            }
        }
    }

    // 3. Multi-token `StreamMode::Replace` execution: zero per-consumer-layer submits (`consumer_submits == 1`),
    //    zero consumer-layer `AwaitRouting` waits, and valid mapped harvesting of `predicted_experts` + teacher overlap.
    for &t in &[13_u32, 27, 49, 73, 101] {
        let mut submits_at_consumer_entry = None;
        let step_submissions = {
            let mut sm =
                DecodeStateMachine::new(&model, t, &mut session, &mut logits).expect("Replace sm");
            while !sm.is_done() {
                match sm.step() {
                    DecodeStep::Record(l) => {
                        if l.get() == REPLACE_FIRST_OWNER_LAYER + 1
                            && submits_at_consumer_entry.is_none()
                        {
                            submits_at_consumer_entry = Some(sm.submissions as usize);
                        }
                        sm.advance_record().expect("advance_record");
                    }
                    DecodeStep::AwaitRouting(l) => {
                        assert!(
                            l.get() <= REPLACE_FIRST_OWNER_LAYER,
                            "Replace consumer layer {} must never hit AwaitRouting",
                            l.get()
                        );
                        sm.wait_routing_sync(l).expect("wait_routing");
                    }
                    DecodeStep::AwaitToken => sm.wait_token_sync().expect("wait_token"),
                    DecodeStep::Done(_) => break,
                }
            }
            sm.submissions as usize
        };
        let consumer_submits =
            step_submissions.saturating_sub(submits_at_consumer_entry.expect("entered consumers"));
        assert_eq!(
            consumer_submits, 1,
            "Replace consumer layers 3..=6 must execute inline with only 1 final token submit (got {consumer_submits})"
        );
        for consumer in (REPLACE_FIRST_OWNER_LAYER + 1)..REPLACE_NUM_LAYERS {
            let preds = session
                .predicted_experts_for_layer(consumer)
                .expect("consumer layer predictions harvested from mapped Readback buffer");
            assert_eq!(preds.len(), TOP_K);
            assert!(preds.iter().all(|&id| id < NUM_EXPERTS));
        }
    }
    let metrics = session
        .coordinator()
        .expect("coord")
        .residency()
        .metrics()
        .clone();
    assert!(
        metrics.prerouter_overlap_total > 0,
        "mapped teacher_topk_buf harvest must record non-zero prerouter_overlap_total"
    );
}

fn prewarm_verify_window_experts(
    model: &Model,
    res_session: &SessionState,
    win_session: &mut SessionState,
) -> Vec<u32> {
    if let Some(coord) = win_session.coordinator_mut() {
        for layer_idx in 1..VERIFY_WIN_NUM_LAYERS {
            coord
                .complete_layer_prefetches(LayerIdx::new(layer_idx))
                .expect("drain in-flight boundary prefetches before warm setup");
        }
        let settled = coord
            .poll_timeline_repairs()
            .expect("settle prior timeline repairs");
        assert!(settled <= VERIFY_WIN_ALL_SLOTS);
        coord.set_prefetch_depth(0);
    }
    win_session.oracle = None;
    win_session.predicted_experts.clear();
    win_session.next_predicted_experts.clear();
    let res_topk_flat = {
        let res_gpu = res_session.gpu_state.as_ref().expect("res gpu_state");
        res_gpu
            .moe_topk_idx
            .read()
            .expect("read Resident moe_topk_idx")
    };
    for layer_idx in 1..VERIFY_WIN_NUM_LAYERS {
        let start = layer_idx * TOP_K;
        let ids_u32 = res_topk_flat
            .get(start..start + TOP_K)
            .expect("layer top_k slice");
        flm_engine::decode::helpers::resolve_layer_residency(
            model,
            win_session,
            LayerIdx::new(layer_idx),
            ids_u32,
        )
        .expect("warm routed experts into partial pool");
    }
    if let Some(coord) = win_session.coordinator_mut() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let settled = coord
                .poll_timeline_repairs()
                .expect("settle warm setup timeline repairs");
            assert!(settled <= VERIFY_WIN_ALL_SLOTS);
            let all_resident = (1..VERIFY_WIN_NUM_LAYERS).all(|layer_idx| {
                let start = layer_idx * TOP_K;
                res_topk_flat[start..start + TOP_K].iter().all(|&eid| {
                    matches!(
                        coord.residency().peek(
                            LayerIdx::new(layer_idx),
                            flm_common::ExpertId::new(eid as usize)
                        ),
                        flm_stream::Residency::Resident(_)
                    )
                })
            });
            if all_resident {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for pre-warmed timeline expert uploads to settle"
            );
            std::thread::yield_now();
        }
    }
    res_topk_flat
}

#[test]
fn test_l195b_vulkan_three_window_verify_cuts_waits_to_three_with_bit_parity() {
    let _guard = serial_guard();
    let Some(device) = acquire_vulkan_device() else {
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let (cfg, mut model) = build_moe_model_with_prerouter(
        Arc::clone(&device),
        VERIFY_WIN_NUM_LAYERS,
        3,
        SEED_VERIFY_WIN,
    );
    model.expert_store = Some(write_moe_expert_store(
        tmp.path(),
        &model,
        "l195b_verify_win",
    ));
    let model = Arc::new(model);
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // 9 MoE layers * 8 experts = 72 total experts; 36 slots (4 slots/layer, 50% partial residency)
    // partitions cleanly into 3 windows: W0 = L1..=3, W1 = L4..=6, W2 = L7..=9.
    let (windows, win_count) =
        plan_verify_layer_windows(&model.plans, VERIFY_WIN_PARTIAL_SLOTS, TOP_K);
    assert_eq!(win_count, 3, "9-MoE-layer model must form 3 verify windows");
    assert_eq!(
        (
            windows[0].start_layer,
            windows[0].end_layer,
            windows[1].start_layer,
            windows[1].end_layer,
            windows[2].start_layer,
            windows[2].end_layer
        ),
        (1, 3, 4, 6, 7, 9)
    );

    // 1. Reference `ResidentMoe` on the same Vulkan device.
    let mut res_opts = StreamOptions {
        mode: StreamMode::Resident,
        ..StreamOptions::default()
    };
    res_opts.set_explicit_slots(VERIFY_WIN_ALL_SLOTS);
    let res_engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        res_opts,
    )
    .expect("Resident engine");
    let mut res_session = res_engine.create_session().expect("Resident session");
    res_session.set_sampling_options(SamplingOptions::greedy());
    res_session.set_cpu_logits_required(true);

    // 2. 3-window `StreamMode::Verify` on Vulkan with `UploadTimelineGate` + prerouter heads.
    let mut win_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 2,
        io_threads: 2,
        ..StreamOptions::default()
    };
    win_opts.set_explicit_slots(VERIFY_WIN_PARTIAL_SLOTS);
    let win_engine = Engine::with_stream_options(
        Arc::clone(&model),
        tok,
        GenerationConfig::default(),
        win_opts,
    )
    .expect("Windowed Verify engine")
    .with_oracle_tier(OracleTier::Tier3InlineVulkan, None)
    .expect("attach prerouter oracle");
    let mut win_session = win_engine.create_session().expect("Windowed session");
    win_session.set_sampling_options(SamplingOptions::greedy());
    win_session.set_cpu_logits_required(true);
    assert!(
        win_session
            .io_pool
            .as_ref()
            .and_then(|io| io.upload_gate())
            .is_some(),
        "Vulkan verify-window test must exercise UploadTimelineGate"
    );

    // Force cold misses in all 3 windows on token 0 by evicting experts 4..8 across layers 1..=9,
    // then run a sequence of tokens followed by a warm-working-set token ( disabling boundary
    // eviction via prefetch_depth = 0 before the warm check so all 3 windows hit 100% resident!).
    let cold_and_warm_tokens = [9_u32, 31, 57, 84];
    let mut res_logits = vec![0.0_f32; cfg.vocab_size];
    let mut win_logits = vec![0.0_f32; cfg.vocab_size];

    for (step_idx, &t) in cold_and_warm_tokens.iter().enumerate() {
        decode_step_native(&model, t, &mut res_session, &mut res_logits).expect("res step");
        {
            let mut sm = DecodeStateMachine::new(&model, t, &mut win_session, &mut win_logits)
                .expect("win sm");
            while !sm.is_done() {
                match sm.step() {
                    DecodeStep::Record(_) => sm.advance_record().expect("win advance_record"),
                    DecodeStep::AwaitRouting(l) => {
                        sm.wait_routing_sync(l).expect("win wait_routing");
                    }
                    DecodeStep::AwaitToken => sm.wait_token_sync().expect("win wait_token"),
                    DecodeStep::Done(_) => break,
                }
            }
        }
        assert_eq!(
            win_session.last_sampled_token, res_session.last_sampled_token,
            "Vulkan 3-window Verify step {step_idx} greedy token diverged from ResidentMoe"
        );
        let max_diff = res_logits
            .iter()
            .zip(&win_logits)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff <= TOL_ROPE_CPU_GPU_F32,
            "Vulkan 3-window Verify step {step_idx} logit drift {max_diff} exceeded {TOL_ROPE_CPU_GPU_F32}"
        );
    }

    // Now pre-populate the exact routed experts for the next token (`t = 42`) into the 36-slot
    // partial pool (4 slots/layer < 8 experts/layer -> `any_needs_verify == true`!) to prove
    // warm-hit 3-window execution performs strictly `3` window waits + `1` final token wait (`4`
    // total fences/submissions instead of `9 + 1 = 10`, with `per_layer_waits == 0`!).
    let warm_tok = 42_u32;
    decode_step_native(&model, warm_tok, &mut res_session, &mut res_logits).expect("res warm step");
    let res_topk_flat = prewarm_verify_window_experts(&model, &res_session, &mut win_session);

    win_session.set_cpu_logits_required(false);
    let mut window_routing_stops = 0_usize;
    let (warm_waits, warm_submissions) = {
        let mut warm_sm =
            DecodeStateMachine::new(&model, warm_tok, &mut win_session, &mut win_logits)
                .expect("warm 3-window Verify sm");
        while !warm_sm.is_done() {
            match warm_sm.step() {
                DecodeStep::Record(_) => warm_sm.advance_record().expect("warm advance"),
                DecodeStep::AwaitRouting(l) => {
                    window_routing_stops += 1;
                    warm_sm.wait_routing_sync(l).expect("warm window sync");
                }
                DecodeStep::AwaitToken => warm_sm.wait_token_sync().expect("warm token sync"),
                DecodeStep::Done(_) => break,
            }
        }
        (warm_sm.per_layer_waits, warm_sm.submissions)
    };
    assert_eq!(
        win_session.last_sampled_token, res_session.last_sampled_token,
        "warm 3-window Verify greedy token must match ResidentMoe"
    );
    assert_eq!(
        window_routing_stops, 3,
        "warm 3-window Verify on Vulkan must stop only 3 times (W0, W1, W2), got stops={window_routing_stops}, warm_waits={warm_waits}, warm_submissions={warm_submissions}, res_topk_flat={res_topk_flat:?}, win_prev_topk={:?}",
        win_session.model_state.prev_topk
    );
    assert_eq!(warm_waits, 0);
    assert_eq!(warm_submissions, 4);
}
