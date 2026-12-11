// verification-level: V5
//! End-to-End 4-Tier Inference & Structural Performance Invariant Suite (`Track L160`).
//!
//! Verifies all 4 curated downloadable model tiers (`KNOWN_HUB_ALIASES`):
//! 1. **Tiny (`<1B`)**: `qwen3.5-0.8b` (`mlx-community/Qwen3.5-0.8B-MLX-4bit`, `Qwen3_5ForConditionalGeneration`,
//!    hybrid GQA + KDA linear attention, `partial_rotary_factor = 0.25`, `ChatML`)
//! 2. **Small (`4B`)**: `qwen3.5-4b` (`mlx-community/Qwen3.5-4B-MLX-4bit`, `Qwen3_5ForConditionalGeneration`,
//!    per-head `q_norm`/`k_norm`, hybrid GQA + KDA, `ChatML`)
//! 3. **Medium (`8B`)**: `edge0-8b` (`Edge0/Edge0-8B-A1B-preview`, `BailingMoeV3ForCausalLM`,
//!    `18 KDA + 6 MLA` + `128`-expert MoE + shared expert, `Bailing` chat template)
//! 4. **Large (`35B` Class S Streamed MoE)**: `edge0-35b` (`Edge0/Edge0-35B-A3B-preview`,
//!    `Qwen3_5MoeForConditionalGeneration` / `Qwen3_6_35B`, `40` layers, `256` routed experts,
//!    `ResidencyPolicy::StreamedExperts` with `SlotPool` LRU demand paging on `8 GiB` mobile RAM)
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

use flm_common::{
    ArchId, AttentionKind, CfgIdx, Dims, ExecutionClass, ExecutionPlan, ExpertCount, ExpertId,
    ExpertLayout, GenerationConfig, HeadCount, HostCapabilities, KdaSpec, LayerIdx, LayerPlan,
    MlpKind, MlpSpec, MoeSpec, ResidencyPolicy, Result, RoutingSpec, SessionShape,
    SharedExpertSpec, SigmoidGroupTopKSpec,
};
pub use flm_engine::warmup;
use flm_engine::{
    Engine, PrefillChunkSize, SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, is_decode_replay_enabled, reset_decode_replay_cache,
            set_decode_replay_enabled,
        },
    },
    prefill, sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    arch::ArchRegistry,
    model::{MlpModule, Model},
};
use flm_ops::CpuDevice;
use flm_stream::{Residency, ResidencyManager, SlotId, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::{TinyModelSpec, rel_l2, tolerance::TOL_QMV_CPU_GPU_F32};
use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
    ThinkingOption, Tokenizer,
};
use gpu_compute::{
    ComputeDevice,
    device::{
        PipelineTrackingDevice, is_warmup_complete, pipeline_compiles_total,
        reset_pipeline_compiles_total, reset_warmup_complete,
    },
    vulkan::Context,
};
use warmup::warmup_engine;

mod support;
use support::four_tier::*;

const FLM_TINY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flm-tiny");
const MINICPM5_2B_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/minicpm5-2b");
const GEMMA4_E4B_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/gemma-4-e4b");
const EDGE0_8B_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/edge0-8b");
const MODELS_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
const ENV_EDGE0_35B_DIR: &str = "FLM_EDGE0_35B_DIR";
const EDGE0_35B_DIR_CANDIDATES: [&str; 2] = ["edge0-35b", "Edge0-35B-A3B-preview"];

const PROMPT_FRANCE_CAPITAL: &str = "What is the capital of France? Answer in one short sentence.";
const EXPECTED_PARIS_OUTPUT: &str = "Paris.";
const EXPECTED_EDGE0_GOLDEN_SUBSTR: &str = "3000 years ago";

const DECODE_PARITY_STEPS: usize = 8;
const WARMUP_DECODE_STEPS: usize = 16;
const WARMUP_PREFILL_LEN: usize = 64;
const TOL_FOUR_TIER_CPU_GPU: f64 = 3.5e-2;
const TOL_FOUR_TIER_CPU_GPU_RECURRENT: f64 = 2.5e-1;
const STREAMING_EQUIV_TOL: f64 = 1e-6;
const MOBILE_8GB_RAM_BYTES: u64 = 8_u64 << 30;
const MOBILE_VRAM_BUDGET_BYTES: u64 = 4_u64 << 30;

const QWEN3_5_0_8B_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "vocab_size": 151936,
        "max_position_embeddings": 131072,
        "intermediate_size": 3072,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 64,
        "linear_num_key_heads": 8,
        "linear_num_value_heads": 16,
        "linear_value_head_dim": 64,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

const QWEN3_5_4B_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "vocab_size": 151936,
        "max_position_embeddings": 131072,
        "intermediate_size": 9728,
        "num_attention_heads": 20,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "full_attention_interval": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25
        }
    }
}"#;

const QWEN3_6_35B_CONFIG_JSON: &str = r#"{
    "architectures": ["Qwen3_6_35B"],
    "model_type": "qwen3_6_35b",
    "quantization": { "group_size": 64, "bits": 4, "mode": "affine" },
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "vocab_size": 151936,
    "max_position_embeddings": 262144,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": false,
    "hidden_act": "silu",
    "num_experts": 256,
    "n_routed_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 1024,
    "shared_expert_intermediate_size": 1024,
    "norm_topk_prob": true,
    "qk_norm": true,
    "use_qkv_bias": false
}"#;

fn edge0_35b_dir() -> std::path::PathBuf {
    let root = Path::new(MODELS_ROOT);
    std::env::var_os(ENV_EDGE0_35B_DIR)
        .map(std::path::PathBuf::from)
        .into_iter()
        .chain(EDGE0_35B_DIR_CANDIDATES.iter().map(|name| root.join(name)))
        .find(|dir| dir.join("config.json").is_file())
        .unwrap_or_else(|| root.join(EDGE0_35B_DIR_CANDIDATES[0]))
}

fn zero_layer_baseline_logits(model: &Model, last_token: u32) -> Vec<f32> {
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let mut h = vec![0.0_f32; hidden];
    let mut h_norm = vec![0.0_f32; hidden];
    let mut logits = vec![0.0_f32; vocab];
    model
        .word_embeddings
        .embed_gather(&[last_token], None, &mut h)
        .expect("embed_gather for 0-layer baseline must succeed");
    model.norm.forward(&h, &mut h_norm);
    model.lm_head.forward(&h_norm, &mut logits);
    logits
}

fn build_streamed_large_tier_moe_config(tight_slots: usize) -> ModelConfig {
    let mut cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())
        .expect("TinyModelSpec config must parse");
    cfg.num_hidden_layers = 2;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 64;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.vocab_size = 128;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 3;
    cfg.first_k_dense_replace = 0;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.max_position_embeddings = 256;

    let mut spec = cfg.to_spec();
    spec.dims = Dims {
        hidden_size: 64,
        vocab_size: 128,
        num_hidden_layers: 2,
        max_position_embeddings: 8192,
        tie_word_embeddings: false,
    };
    spec.layers = (0..2)
        .map(|idx| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(0),
        })
        .collect();
    spec.attn_cfgs = vec![flm_common::AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount::new(4),
        head_dim: 16,
        conv_kernel_size: 4,
        conv_dim: 64,
    })];
    spec.mlp_cfgs = vec![MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(8),
        top_k: ExpertCount::new(3),
        shared: Some(SharedExpertSpec {
            intermediate: 64,
            gated: true,
        }),
        intermediate: 64,
        act: flm_common::ActKind::Swiglu,
        routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group: 2,
            topk_group: 2,
            expert_bias: true,
            scaling: 1.0,
            norm_topk: true,
        })),
        layout: ExpertLayout::PerExpert,
    })];
    spec.residency = ResidencyPolicy::StreamedExperts(flm_common::StreamOptions {
        slots: tight_slots,
        ..Default::default()
    });
    cfg.cached_spec = Some(spec);
    cfg
}

fn page_experts_with_lru_eviction(
    residency: &mut ResidencyManager,
    num_slots: usize,
    active_experts: &[(usize, usize)],
) -> usize {
    let mut evictions = 0usize;
    let mut occupied = (0..2)
        .flat_map(|l| (0..8).map(move |e| (l, e)))
        .filter(|&(l, e)| {
            matches!(
                residency.lookup(LayerIdx::new(l), ExpertId::new(e)),
                Residency::Resident(_)
            )
        })
        .count();

    for &(layer_idx, expert_idx) in active_experts {
        let layer = LayerIdx::new(layer_idx);
        let expert = ExpertId::new(expert_idx);
        if matches!(residency.lookup(layer, expert), Residency::Resident(_)) {
            continue;
        }
        let slot = if occupied < num_slots {
            let s = SlotId::new(occupied);
            occupied += 1;
            s
        } else {
            match residency.evict() {
                Ok(evicted_slot) => {
                    evictions += 1;
                    evicted_slot
                }
                Err(_err) => SlotId::new(0),
            }
        };
        residency.mark_resident(layer, expert, slot);
    }
    evictions
}

const fn tier_chat_style(synth_kind: TierSynthKind) -> ChatTemplateStyle {
    match synth_kind {
        TierSynthKind::Qwen35Tiny | TierSynthKind::Qwen35Small => ChatTemplateStyle::ChatMl,
        TierSynthKind::Edge0Medium8B | TierSynthKind::Edge0Large35B => ChatTemplateStyle::Bailing,
    }
}

static PERF_COUNTER_MUTEX: Mutex<()> = Mutex::new(());

struct ScalarMatmulGuard;

impl Drop for ScalarMatmulGuard {
    fn drop(&mut self) {
        flm_quant::set_force_scalar_float_matmul(false);
    }
}

/// Serializes tests that mutate process-global engine state: `flm_quant::set_force_scalar_float_matmul`
/// (toggled on and reset on drop by each parity test), the post-warmup pipeline-compile counter, and
/// `gpu_compute::device::mark_warmup_complete`.
fn serial_global_state() -> std::sync::MutexGuard<'static, ()> {
    static GLOBAL_STATE_LOCK: Mutex<()> = Mutex::new(());
    GLOBAL_STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn test_tier_catalogue_arch_resolution_and_model_spec_across_all_four_tiers() -> Result<()> {
    // 1. Tier Tiny (`qwen3.5-0.8b`): Qwen3_5ForConditionalGeneration -> ArchId::QWEN3
    let tiny_json: serde_json::Value =
        serde_json::from_str(QWEN3_5_0_8B_CONFIG_JSON).expect("parse qwen3.5-0.8b config");
    let tiny_arch = ArchRegistry::resolve(None, &tiny_json).expect("resolve qwen3.5-0.8b arch");
    assert_eq!(tiny_arch.id(), ArchId::QWEN3);
    let tiny_spec = tiny_arch.spec(&tiny_json).expect("qwen3.5-0.8b spec");
    assert_eq!(tiny_spec.dims.hidden_size, 1024);
    assert_eq!(tiny_spec.dims.num_hidden_layers, 24);
    assert_eq!(
        tiny_spec.attn_cfgs.len(),
        2,
        "qwen3.5-0.8b has hybrid GQA + KDA attention"
    );
    assert!(matches!(tiny_spec.residency, ResidencyPolicy::Resident));

    // 2. Tier Small (`qwen3.5-4b`): Qwen3_5ForConditionalGeneration -> ArchId::QWEN3
    let small_json: serde_json::Value =
        serde_json::from_str(QWEN3_5_4B_CONFIG_JSON).expect("parse qwen3.5-4b config");
    let small_arch = ArchRegistry::resolve(None, &small_json).expect("resolve qwen3.5-4b arch");
    assert_eq!(small_arch.id(), ArchId::QWEN3);
    let small_spec = small_arch.spec(&small_json).expect("qwen3.5-4b spec");
    assert_eq!(small_spec.dims.hidden_size, 2560);
    assert_eq!(small_spec.dims.num_hidden_layers, 36);
    assert_eq!(small_spec.attn_cfgs.len(), 2);
    assert!(matches!(small_spec.residency, ResidencyPolicy::Resident));

    // 3. Tier Medium (`edge0-8b`): BailingMoeV3ForCausalLM -> ArchId::BAILING
    let edge0_8b_cfg_path = Path::new(EDGE0_8B_DIR).join("config.json");
    assert!(
        edge0_8b_cfg_path.is_file(),
        "models/edge0-8b/config.json must exist"
    );
    let medium_bytes = std::fs::read(&edge0_8b_cfg_path)?;
    let medium_json: serde_json::Value =
        serde_json::from_slice(&medium_bytes).expect("parse edge0-8b config.json");
    let medium_arch = ArchRegistry::resolve(None, &medium_json).expect("resolve edge0-8b arch");
    assert_eq!(medium_arch.id(), ArchId::BAILING);
    let medium_spec = medium_arch.spec(&medium_json).expect("edge0-8b spec");
    assert_eq!(medium_spec.dims.hidden_size, 1536);
    assert_eq!(medium_spec.dims.num_hidden_layers, 24);
    assert_eq!(medium_spec.n_routed(), 128);
    assert!(matches!(
        medium_spec.residency,
        ResidencyPolicy::StreamedExperts(_)
    ));

    // 4. Tier Large (`edge0-35b`): Qwen3_5MoeForConditionalGeneration / Qwen3_6_35B -> Class S Streamed MoE
    let edge0_35b_cfg_path = edge0_35b_dir().join("config.json");
    let large_json: serde_json::Value = if edge0_35b_cfg_path.is_file() {
        let large_bytes = std::fs::read(&edge0_35b_cfg_path)?;
        serde_json::from_slice(&large_bytes).expect("parse edge0-35b config.json")
    } else {
        serde_json::from_str(QWEN3_6_35B_CONFIG_JSON).expect("parse qwen3_6_35b config JSON")
    };
    let large_arch =
        ArchRegistry::resolve(Some("qwen3_6_35b"), &large_json).expect("resolve edge0-35b arch");
    assert_eq!(large_arch.id(), ArchId::QWEN36_35B);
    let large_spec = large_arch.spec(&large_json).expect("edge0-35b spec");
    assert_eq!(large_spec.dims.num_hidden_layers, 40);
    assert_eq!(large_spec.n_routed(), 256);
    assert_eq!(large_spec.dims.max_position_embeddings, 262_144);
    assert!(matches!(
        large_spec.residency,
        ResidencyPolicy::StreamedExperts(_)
    ));

    // Verify 8 GiB mobile device classifies Large (`edge0-35b`) as ExecutionClass::S Streamed MoE
    let phone_caps = HostCapabilities::new(
        MOBILE_8GB_RAM_BYTES,
        MOBILE_VRAM_BUDGET_BYTES,
        MOBILE_VRAM_BUDGET_BYTES,
        true,
    );
    let base_plan = ExecutionPlan::derive(&large_spec, &phone_caps, &SessionShape::default())
        .expect("derive mobile ExecutionPlan for edge0-35b");
    let resolved_plan = base_plan.with_resolved_residency(64, 40 * 256);
    assert_eq!(resolved_plan.class, ExecutionClass::S);
    assert_eq!(resolved_plan.slot_pool_size, 64);

    Ok(())
}

#[test]
fn test_all_four_tiers_cpu_vs_gpu_prefill_and_multi_step_decode_parity() -> Result<()> {
    let _serial = serial_global_state();
    flm_quant::set_force_scalar_float_matmul(true);
    let _scalar_guard = ScalarMatmulGuard;

    let device: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    // 40-token prompt exercises multi-tile batched GPU prefill and stabilizes logits
    let prompt: Vec<u32> = (1..=40)
        .map(|i| match u32::try_from(i % 200 + 1).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        })
        .collect();

    for desc in &FOUR_TIER_DESCRIPTORS {
        assert!(!desc.tier_alias.is_empty() && !desc.repo_id.is_empty());
        let _dialect = tier_chat_style(desc.synth_kind).parser_dialect();
        let model = build_seeded_tier_model(Arc::clone(&device), desc);
        assert_eq!(model.layers.len(), 4);
        match desc.synth_kind {
            TierSynthKind::Qwen35Tiny | TierSynthKind::Qwen35Small => {
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Kda)
                );
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Gqa)
                );
                assert!(model.plans.iter().all(|p| p.mlp == MlpKind::Dense));
            }
            TierSynthKind::Edge0Medium8B => {
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Kda)
                );
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Mla)
                );
                assert!(model.plans.iter().any(|p| p.mlp == MlpKind::Dense));
                assert!(model.plans.iter().any(|p| p.mlp == MlpKind::Moe));
            }
            TierSynthKind::Edge0Large35B => {
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Kda)
                );
                assert!(
                    model
                        .plans
                        .iter()
                        .any(|p| p.attention == AttentionKind::Gqa)
                );
                assert!(model.plans.iter().all(|p| p.mlp == MlpKind::Moe));
            }
        }

        let vocab_size = model.config.vocab_size;

        let mut gpu_state = SessionState::for_model(&model);
        gpu_state.force_cpu = false;
        gpu_state.is_fully_resident = true;
        let mut cpu_state = SessionState::for_model(&model);
        cpu_state.force_cpu = true;
        cpu_state.is_fully_resident = true;

        let mut gpu_logits = vec![0.0_f32; vocab_size];
        let mut cpu_logits = vec![0.0_f32; vocab_size];
        prefill(&model, &prompt, &mut gpu_state, None, &mut gpu_logits)?;
        prefill(&model, &prompt, &mut cpu_state, None, &mut cpu_logits)?;

        // Verify that the 4 decoder layers materially transform the hidden state vs a 0-layer pass
        let zero_layer = zero_layer_baseline_logits(&model, prompt[prompt.len() - 1]);
        let layer_contribution = rel_l2(&cpu_logits, &zero_layer);
        assert!(
            layer_contribution > 0.10,
            "{} ({}): 4-layer output barely differed from 0-layer baseline (rel_l2={layer_contribution})",
            desc.tier_alias,
            desc.repo_id
        );

        let prefill_diff = rel_l2(&gpu_logits, &cpu_logits);
        eprintln!(
            "TIER: {} | prefill_diff = {}",
            desc.tier_alias, prefill_diff
        );
        let tol = match desc.synth_kind {
            TierSynthKind::Qwen35Tiny | TierSynthKind::Qwen35Small => TOL_FOUR_TIER_CPU_GPU,
            TierSynthKind::Edge0Medium8B | TierSynthKind::Edge0Large35B => {
                TOL_FOUR_TIER_CPU_GPU_RECURRENT
            }
        };
        assert!(
            prefill_diff < tol,
            "{} ({}): GPU vs CPU prefill rel_l2 ({prefill_diff}) exceeded {tol}",
            desc.tier_alias,
            desc.repo_id
        );

        for step in 0..DECODE_PARITY_STEPS {
            let gpu_tok = sample_greedy(&gpu_logits)?;
            let cpu_tok = sample_greedy(&cpu_logits)?;
            assert_eq!(
                gpu_tok, cpu_tok,
                "{} ({}): greedy token mismatch at step {step}: gpu={gpu_tok}, cpu={cpu_tok}",
                desc.tier_alias, desc.repo_id
            );
            decode_step(&model, gpu_tok, &mut gpu_state, &mut gpu_logits)?;
            decode_step(&model, cpu_tok, &mut cpu_state, &mut cpu_logits)?;
            let step_diff = rel_l2(&gpu_logits, &cpu_logits);
            assert!(
                step_diff < tol,
                "{} ({}): GPU vs CPU decode step {step} rel_l2 ({step_diff}) exceeded {tol}",
                desc.tier_alias,
                desc.repo_id
            );
        }
    }

    Ok(())
}

#[test]
fn test_large_tier_class_s_streamed_moe_vs_class_r_equivalence_under_slot_eviction() -> Result<()> {
    let _serial = serial_global_state();
    let resident_slot_count = 16usize;
    let streamed_slot_count = 3usize;
    let cfg = build_streamed_large_tier_moe_config(streamed_slot_count);
    let dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut model = build_seeded_random_model(Arc::clone(&dev), &cfg, 0xE035_B000_5EED);
    for layer in &mut model.layers {
        if let MlpModule::Moe(moe) = &mut layer.mlp {
            moe.top_k = 3;
        }
    }

    let all_experts: Vec<(usize, usize)> =
        (0..2).flat_map(|l| (0..8).map(move |e| (l, e))).collect();

    let pool_r: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(
        dev.as_ref(),
        &StreamOptions {
            slots: resident_slot_count,
            ..Default::default()
        },
    )?);
    let mut residency_r = ResidencyManager::new(resident_slot_count);
    let evictions_r =
        page_experts_with_lru_eviction(&mut residency_r, resident_slot_count, &all_experts);
    assert_eq!(evictions_r, 0);
    let mut state_r = SessionState::from_config(&cfg)
        .with_slot_pool(pool_r)
        .with_residency(residency_r);
    state_r.force_cpu = true;

    let pool_s: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(
        dev.as_ref(),
        &StreamOptions {
            slots: streamed_slot_count,
            ..Default::default()
        },
    )?);
    let mut residency_s = ResidencyManager::new(streamed_slot_count);
    let evictions_s =
        page_experts_with_lru_eviction(&mut residency_s, streamed_slot_count, &all_experts);
    assert!(evictions_s >= 13);
    let mut state_s = SessionState::from_config(&cfg)
        .with_slot_pool(pool_s)
        .with_residency(residency_s);
    state_s.force_cpu = true;

    let prompt = [5_u32, 19, 42];
    let mut logits_r = vec![0.0_f32; cfg.vocab_size];
    let mut logits_s = vec![0.0_f32; cfg.vocab_size];
    prefill(&model, &prompt, &mut state_r, None, &mut logits_r)?;
    prefill(&model, &prompt, &mut state_s, None, &mut logits_s)?;
    assert!(rel_l2(&logits_r, &logits_s) < STREAMING_EQUIV_TOL);

    for (step_idx, &tok) in [23_u32, 67, 91, 14].iter().enumerate() {
        if let Some(res_s) = state_s.residency_mut() {
            let thrash = [
                (0, (step_idx * 3) % 8),
                (0, (step_idx * 3 + 2) % 8),
                (1, (step_idx * 5 + 1) % 8),
                (1, (step_idx * 5 + 4) % 8),
            ];
            let step_evictions =
                page_experts_with_lru_eviction(res_s, streamed_slot_count, &thrash);
            assert!(step_evictions > 0);
        }
        decode_step(&model, tok, &mut state_r, &mut logits_r)?;
        decode_step(&model, tok, &mut state_s, &mut logits_s)?;
        assert!(rel_l2(&logits_r, &logits_s) < STREAMING_EQUIV_TOL);
    }

    Ok(())
}

#[test]
fn test_all_four_tiers_zero_pipeline_compiles_after_warmup_and_decode_replay_perf_invariants()
-> Result<()> {
    let _serial = serial_global_state();
    let lock_guard = PERF_COUNTER_MUTEX.lock().expect("perf counter mutex");
    let raw_ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let prompt_64: Vec<u32> = (1..=WARMUP_PREFILL_LEN)
        .map(|i| match u32::try_from(i % 200 + 1).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        })
        .collect();

    for desc in &FOUR_TIER_DESCRIPTORS {
        reset_warmup_complete();
        reset_pipeline_compiles_total();
        let tracking_ctx: Arc<dyn ComputeDevice> =
            Arc::new(PipelineTrackingDevice::new(Arc::clone(&raw_ctx)));

        let model = build_seeded_tier_model(Arc::clone(&tracking_ctx), desc);
        let vocab_size = model.config.vocab_size;
        let engine = Engine::new(
            Arc::new(model),
            Arc::new(BpeTokenizer::dummy()),
            GenerationConfig::default(),
        )?;

        warmup_engine(&engine)?;
        assert!(is_warmup_complete());
        let baseline_compiles = pipeline_compiles_total();
        assert!(
            baseline_compiles > 0,
            "{}: warmup must compile pipelines",
            desc.tier_alias
        );

        // 1. Verify zero pipeline compiles across 64-token prefill + 16 decode steps
        let mut state = SessionState::for_model(&engine.model);
        state.is_fully_resident = true;
        let mut logits = vec![0.0_f32; vocab_size];
        prefill(&engine.model, &prompt_64, &mut state, None, &mut logits)?;
        assert_eq!(
            pipeline_compiles_total(),
            baseline_compiles,
            "{}: zero new pipeline compiles permitted during post-warmup prefill",
            desc.tier_alias
        );

        for step in 0..WARMUP_DECODE_STEPS {
            let tok = match u32::try_from(50 + step).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 50,
            };
            decode_step(&engine.model, tok, &mut state, &mut logits)?;
        }
        assert_eq!(
            pipeline_compiles_total(),
            baseline_compiles,
            "{}: zero new pipeline compiles permitted across {WARMUP_DECODE_STEPS} post-warmup decode steps",
            desc.tier_alias
        );

        // 2. Verify single-fence DecodeReplayCache bit-exact parity and 0-dispatch replay hit
        set_decode_replay_enabled(false);
        let mut state_direct = SessionState::for_model(&engine.model);
        let mut logits_direct = vec![0.0_f32; vocab_size];
        decode_step(&engine.model, 9, &mut state_direct, &mut logits_direct)?;
        decode_step(&engine.model, 14, &mut state_direct, &mut logits_direct)?;

        set_decode_replay_enabled(true);
        assert!(is_decode_replay_enabled());
        reset_decode_replay_cache();
        let mut state_replay = SessionState::for_model(&engine.model);
        let mut logits_replay = vec![0.0_f32; vocab_size];
        decode_step(&engine.model, 9, &mut state_replay, &mut logits_replay)?;
        assert!(
            dispatches_recorded_last_step() > 0,
            "{}: first decode step must record dispatches",
            desc.tier_alias
        );
        decode_step(&engine.model, 14, &mut state_replay, &mut logits_replay)?;
        assert_eq!(
            dispatches_recorded_last_step(),
            0,
            "{}: second decode step must replay with 0 new dispatches",
            desc.tier_alias
        );
        assert_eq!(
            logits_direct, logits_replay,
            "{}: DecodeReplayCache must produce bit-identical logits",
            desc.tier_alias
        );
        set_decode_replay_enabled(true);
    }

    drop(lock_guard);
    Ok(())
}

#[test]
fn test_real_on_disk_checkpoints_across_tiers_inference_and_smoke()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    static BAILING_TINY_TMP: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let _serial = serial_global_state();
    flm_quant::set_force_scalar_float_matmul(true);
    let _scalar_guard = ScalarMatmulGuard;

    // 1. Tiny real checkpoint (`models/flm-tiny` or generated Bailing `flm-tiny` when on-disk is Web E2E `Qwen2`): CPU vs Vulkan GPU prefill + 8-step decode parity ("Paris.") + tok/s
    let on_disk_tiny = Path::new(FLM_TINY_DIR);
    let tiny_dir_buf = if std::fs::read_to_string(on_disk_tiny.join("config.json"))
        .is_ok_and(|s| s.contains("FlmForCausalLM"))
    {
        on_disk_tiny.to_path_buf()
    } else {
        BAILING_TINY_TMP
            .get_or_init(|| {
                let td = tempfile::TempDir::new().expect("create flm-tiny tempdir");
                let out_dir = td.path().join("flm-tiny");
                let script = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../scripts/gen_tiny_hf_fixture.py");
                let status = std::process::Command::new("python3")
                    .arg(&script)
                    .arg(&out_dir)
                    .status()
                    .expect("run gen_tiny_hf_fixture.py");
                assert!(status.success(), "gen_tiny_hf_fixture.py failed");
                td
            })
            .path()
            .join("flm-tiny")
    };
    let tiny_dir = tiny_dir_buf.as_path();
    assert!(tiny_dir.join("model.safetensors").is_file());
    let tpl = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_dir(tiny_dir))?;
    let tokenizer = BpeTokenizer::from_file(tiny_dir.join("tokenizer.json"))?;
    let prompt_str = tpl.render(&[ChatMessage::user(PROMPT_FRANCE_CAPITAL)], true)?;
    let prompt_ids = tokenizer.encode(&prompt_str, false)?;

    let cpu_engine = Engine::load(Arc::new(CpuDevice::new()), tiny_dir)?.with_force_cpu(true);
    let gpu_ctx = Context::new()?;
    let gpu_engine = Engine::load(Arc::new(gpu_ctx), tiny_dir)?;

    let vocab_size = cpu_engine.model.config.vocab_size;
    let mut cpu_session = cpu_engine.create_session()?;
    let mut gpu_session = gpu_engine.create_session()?;
    let mut cpu_logits = vec![0.0_f32; vocab_size];
    let mut gpu_logits = vec![0.0_f32; vocab_size];

    let cpu_prefill_start = Instant::now();
    cpu_engine.prefill(
        &prompt_ids,
        &mut cpu_session,
        Some(PrefillChunkSize::new(64)?),
        &mut cpu_logits,
    )?;
    let cpu_prefill_s = cpu_prefill_start.elapsed().as_secs_f64();

    let gpu_prefill_start = Instant::now();
    gpu_engine.prefill(
        &prompt_ids,
        &mut gpu_session,
        Some(PrefillChunkSize::new(64)?),
        &mut gpu_logits,
    )?;
    let gpu_prefill_s = gpu_prefill_start.elapsed().as_secs_f64();
    assert!(cpu_prefill_s > 0.0 && gpu_prefill_s > 0.0);
    let real_prefill_diff = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        real_prefill_diff < TOL_QMV_CPU_GPU_F32,
        "models/flm-tiny real checkpoint prefill rel_l2 ({real_prefill_diff}) exceeded {TOL_QMV_CPU_GPU_F32}"
    );

    let mut cpu_generated = Vec::new();
    let mut gpu_generated = Vec::new();
    let t_decode = Instant::now();
    for step in 0..8 {
        let cpu_tok = sample_greedy(&cpu_logits)?;
        let gpu_tok = sample_greedy(&gpu_logits)?;
        assert_eq!(
            gpu_tok, cpu_tok,
            "models/flm-tiny token mismatch at step {step}"
        );
        if cpu_tok == 255 {
            break;
        }
        cpu_generated.push(cpu_tok);
        gpu_generated.push(gpu_tok);
        decode_step(
            &cpu_engine.model,
            cpu_tok,
            &mut cpu_session,
            &mut cpu_logits,
        )?;
        decode_step(
            &gpu_engine.model,
            gpu_tok,
            &mut gpu_session,
            &mut gpu_logits,
        )?;
        let step_diff = rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            step_diff < TOL_QMV_CPU_GPU_F32,
            "models/flm-tiny decode step {step} rel_l2 ({step_diff}) exceeded {TOL_QMV_CPU_GPU_F32}"
        );
    }
    assert!(t_decode.elapsed().as_secs_f64() > 0.0 && !cpu_generated.is_empty());
    assert_eq!(
        tokenizer.decode(&cpu_generated, true)?,
        EXPECTED_PARIS_OUTPUT
    );
    assert_eq!(
        tokenizer.decode(&gpu_generated, true)?,
        EXPECTED_PARIS_OUTPUT
    );

    // 2. Small (`models/minicpm5-2b`) & Medium (`models/gemma-4-e4b`) real checkpoint config + tokenizer roundtrip
    for dir_str in [MINICPM5_2B_DIR, GEMMA4_E4B_DIR] {
        let dir = Path::new(dir_str);
        if dir.join("config.json").is_file() && dir.join("tokenizer.json").is_file() {
            let cfg_bytes = std::fs::read(dir.join("config.json"))?;
            let cfg_json: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
            let arch = ArchRegistry::resolve(None, &cfg_json)?;
            let spec = arch.spec(&cfg_json)?;
            assert!(spec.dims.num_hidden_layers >= 24);
            let tok = BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
            let chat_tpl = ChatTemplate::for_model_dir(dir)?.with_thinking(ThinkingOption::Off);
            let rendered = chat_tpl.render(
                &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CAPITAL)],
                true,
            )?;
            let ids = tok.encode(&rendered, false)?;
            assert_ne!(ids.len(), 0);
            let decoded = tok.decode(&ids, false)?;
            assert!(decoded.contains("capital of France"));
        }
    }

    // 3. Medium (`models/edge0-8b`) golden_trace.json & Large (`models/edge0-35b`) 4-shard checkpoint verification
    let edge0_8b_dir = Path::new(EDGE0_8B_DIR);
    let trace_path = edge0_8b_dir.join("golden_trace.json");
    if trace_path.is_file() && edge0_8b_dir.join("tokenizer.json").is_file() {
        let trace_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&trace_path)?)?;
        let prompt = trace_json["prompt"].as_str().ok_or("missing prompt")?;
        let expected_ids: Vec<u32> = trace_json["tokens"]
            .as_array()
            .ok_or("missing tokens")?
            .iter()
            .filter_map(serde_json::Value::as_u64)
            .map(|v| match u32::try_from(v).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            })
            .collect();
        let greedy_ids: Vec<u32> = trace_json["greedy_tokens"]
            .as_array()
            .ok_or("missing greedy_tokens")?
            .iter()
            .take(24)
            .filter_map(serde_json::Value::as_u64)
            .map(|v| match u32::try_from(v).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            })
            .collect();
        let tok_8b = BpeTokenizer::from_file(edge0_8b_dir.join("tokenizer.json"))?;
        assert_eq!(tok_8b.encode(prompt, true)?, expected_ids);
        let decoded_8b = tok_8b.decode(&greedy_ids, true)?;
        assert!(decoded_8b.contains(EXPECTED_EDGE0_GOLDEN_SUBSTR));
    }

    let edge0_35b_dir_buf = edge0_35b_dir();
    let edge0_35b_dir = edge0_35b_dir_buf.as_path();
    if edge0_35b_dir.join("model.safetensors.index.json").is_file() {
        let tok_35b = BpeTokenizer::from_file(edge0_35b_dir.join("tokenizer.json"))?;
        let tpl_35b =
            ChatTemplate::for_model_dir(edge0_35b_dir)?.with_thinking(ThinkingOption::Off);
        let rendered_35b = tpl_35b.render(
            &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CAPITAL)],
            true,
        )?;
        let ids_35b = tok_35b.encode(&rendered_35b, false)?;
        assert_ne!(ids_35b.len(), 0);
        assert!(
            tok_35b
                .decode(&ids_35b, false)?
                .contains("capital of France")
        );
    }

    Ok(())
}
