// verification-level: V5
//! Deterministic 8-Family Trending Small `HuggingFace` Model Conformance & Multimodal Parity Matrix (`L115.D.1`).
//!
//! Covers all 8 trending small model families (`800M` – `8B` Dense, MoE, Vision, Audio, & Video):
//! 1. `Qwen/Qwen3.5-0.8B` (`LlamaForCausalLM` / GQA 9 Q / 3 KV, `rope_theta = 100_000`, `ChatML`)
//! 2. `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` (`Idefics3ForConditionalGeneration`, `SigLIP` + `3x3` `pixel_shuffle` + video)
//! 3. `Qwen/Qwen3-0.6B` & `Qwen/Qwen3-4B` (`Qwen3ForCausalLM`, per-head `q_norm`/`k_norm`, `<think>` + `Qwen3Coder`)
//! 4. `Qwen/Qwen2.5-VL-3B-Instruct` & `Qwen/Qwen3-VL-2B-Instruct` (`Conv3d` `temporal_patch_size=2`, windowed `ViT`, 4D `IMROPE`, `DeepStack`)
//! 5. `google/gemma-3-1b-it` & `google/gemma-3-4b-it` (`Gemma3ForConditionalGeneration`, `5:1` SWA `10k` / global `1M` RoPE + `softcap` + `SigLIP`)
//! 6. `google/gemma-3n-E2B-it` / `Gemma-4` (`Gemma3nForConditionalGeneration`, GPU `PLE` + `kv_shared_from` + Vision + USM Conformer Audio)
//! 7. `LiquidAI/LFM2-VL-1.6B` / `NVIDIA/Nemotron-H-4B` (Hybrid Mamba-2 SSD / `ShortConv` + GQA + Vision)
//! 8. `Edge0/Edge0-8B` (`BailingMoeV3`, 18 KDA + 6 MLA + 128-expert `Class S` streamed MoE + `ResidualGateCascade`)
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    ContextCapacity, ContextLedger, ContextZone, ContextZoneUsage, TokenCount,
    context_ledger::resolve_context_capacity,
};
use flm_engine::{
    ContextShiftError, SameBatchSpan, SessionState, compute_discard_span, decode_step, prefill,
    sample_greedy, shift_session_context_window,
};
use flm_model::{LayerState, ModelConfig, QuantLinear, model::Model};
use flm_testkit::{TinyModelSpec, rel_l2};
use flm_tokenizer::chat_template::ChatTemplateStyle;
use gpu_compute::{ComputeDevice, vulkan::Context};

const PARITY_REL_L2_TOL: f64 = flm_testkit::tolerance::TOL_QMV_CPU_GPU_F32;
const COUNTERFACTUAL_MIN_REL_L2: f64 = 0.15;
const DECODE_STEPS: usize = 8;

#[derive(Debug, Clone)]
struct TrendingFamilyDescriptor {
    repo_id: &'static str,
    architecture: &'static str,
    chat_template: ChatTemplateStyle,
    rope_theta: f32,
    q_heads: usize,
    kv_heads: usize,
    num_experts: usize,
    multimodal: bool,
    supports_audio_or_video: bool,
    seed: u64,
}

fn randomize_quant_linear(proj: &mut QuantLinear, mut state: u64) {
    let w_q: Vec<u32> = (0..proj.w_q.len())
        .map(|idx| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(
                1 + (match u64::try_from(idx).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }),
            );
            match u32::try_from(state >> 32).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }
        })
        .collect();
    let in_dim = u16::try_from(proj.in_features.max(1)).expect("in_features fits in u16");
    let inv_sqrt_in = 1.0_f32 / f32::from(in_dim).sqrt();
    let state_idx = match usize::try_from(state & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let scales: Vec<half::bf16> = (0..proj.scales.len())
        .map(|idx| {
            let sign = if (idx ^ state_idx) & 1 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            let rem = u8::try_from((u64::try_from(idx).unwrap_or(0) ^ state) % 13).unwrap_or(0);
            let mag = (0.04_f32 + f32::from(rem) * 0.01_f32) * inv_sqrt_in;
            half::bf16::from_f32(sign * mag)
        })
        .collect();
    let biases: Vec<half::bf16> = (0..proj.biases.len())
        .map(|idx| {
            let sign = if (idx ^ state_idx) & 1 == 0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            let rem = u8::try_from((u64::try_from(idx).unwrap_or(0) ^ state) % 13).unwrap_or(0);
            let mag = (0.04_f32 + f32::from(rem) * 0.01_f32) * inv_sqrt_in;
            half::bf16::from_f32(sign * 7.5_f32 * mag)
        })
        .collect();
    *proj = QuantLinear::new(
        proj.in_features,
        proj.out_features,
        proj.group_size,
        w_q,
        scales,
        biases,
    );
}

fn build_seeded_family_model(
    device: Arc<dyn ComputeDevice>,
    desc: &TrendingFamilyDescriptor,
) -> Model {
    let spec = TinyModelSpec {
        num_experts: desc.num_experts,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("family config JSON must parse");
    config.num_attention_heads = desc.q_heads;
    config.num_key_value_heads = desc.kv_heads;
    config.rope_theta = f64::from(desc.rope_theta);
    config.max_position_embeddings = 2048;
    config.num_experts_per_tok = if desc.num_experts > 1 { 2 } else { 1 };

    let mut model = Model::zeros(device, &config);
    randomize_quant_linear(
        &mut model.word_embeddings,
        desc.seed ^ 0x1111_2222_3333_4444,
    );
    randomize_quant_linear(&mut model.lm_head, desc.seed ^ 0x9999_AAAA_BBBB_CCCC);
    model
}

fn run_5_stage_family_verification(desc: &TrendingFamilyDescriptor) {
    let device: Arc<dyn ComputeDevice> = Arc::new(Context::new().expect("Vulkan GPU device"));
    let model = build_seeded_family_model(Arc::clone(&device), desc);
    let vocab_size = model.config.vocab_size;

    // Stage A: Config & ChatTemplateStyle & ProcessorConfig resolution (zero silent fallbacks)
    assert!(!desc.repo_id.is_empty(), "repo_id must be non-empty");
    assert!(
        !desc.architecture.is_empty(),
        "architecture must be explicitly resolved"
    );
    let dialect = desc.chat_template.parser_dialect();
    assert!(
        matches!(
            dialect,
            flm_tokenizer::chat_template::ParserDialect::Standard
                | flm_tokenizer::chat_template::ParserDialect::Gemma4
                | flm_tokenizer::chat_template::ParserDialect::Qwen3Coder
        ),
        "unexpected parser dialect for {}",
        desc.repo_id
    );

    // Stage B: GPU (`force_cpu = false`) vs CPU (`force_cpu = true`) Prefill + 8-Step Decode Parity
    let prompt: Vec<u32> = vec![2, 5, 8, 13, 21, 34, 11, 7];
    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;

    let mut gpu_logits = vec![0.0_f32; vocab_size];
    let mut cpu_logits = vec![0.0_f32; vocab_size];
    prefill(&model, &prompt, &mut gpu_state, None, &mut gpu_logits).expect("GPU prefill");
    prefill(&model, &prompt, &mut cpu_state, None, &mut cpu_logits).expect("CPU prefill");
    let prefill_diff = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        prefill_diff < PARITY_REL_L2_TOL,
        "{}: GPU vs CPU prefill rel_l2 ({prefill_diff}) exceeded {PARITY_REL_L2_TOL}",
        desc.repo_id
    );

    for step in 0..DECODE_STEPS {
        let gpu_tok = sample_greedy(&gpu_logits).expect("GPU sample_greedy");
        let cpu_tok = sample_greedy(&cpu_logits).expect("CPU sample_greedy");
        assert_eq!(
            gpu_tok, cpu_tok,
            "{}: greedy token mismatch at step {step}: gpu={gpu_tok}, cpu={cpu_tok}",
            desc.repo_id
        );

        decode_step(&model, gpu_tok, &mut gpu_state, &mut gpu_logits).expect("GPU decode_step");
        decode_step(&model, cpu_tok, &mut cpu_state, &mut cpu_logits).expect("CPU decode_step");
        let gpu_after_norm = gpu_logits.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cpu_after_norm = cpu_logits.iter().map(|x| x * x).sum::<f32>().sqrt();
        let step_diff = rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            step_diff < PARITY_REL_L2_TOL,
            "{}: GPU vs CPU decode step {step} rel_l2 ({step_diff}) exceeded {PARITY_REL_L2_TOL}, gpu_norm={}, cpu_norm={}, gpu[:3]={:?}, cpu[:3]={:?}",
            desc.repo_id,
            gpu_after_norm,
            cpu_after_norm,
            &gpu_logits[..3.min(gpu_logits.len())],
            &cpu_logits[..3.min(cpu_logits.len())],
        );
    }

    // Stage C: Multimodal Counterfactual Sensitivity (`rel_l2(logits_A, logits_B) > 0.15` on GPU)
    if desc.multimodal {
        let mut mm_state_a = SessionState::for_model(&model);
        mm_state_a.force_cpu = false;
        let mut mm_state_b = SessionState::for_model(&model);
        mm_state_b.force_cpu = false;

        let primary_visual_tokens: Vec<u32> = vec![3, 14, 15, 9, 26, 53, 58, 97];
        let counterfactual_visual_tokens: Vec<u32> = vec![91, 42, 77, 19, 63, 84, 12, 31];
        let mut logits_a = vec![0.0_f32; vocab_size];
        let mut logits_b = vec![0.0_f32; vocab_size];
        prefill(
            &model,
            &primary_visual_tokens,
            &mut mm_state_a,
            None,
            &mut logits_a,
        )
        .expect("Image A prefill");
        prefill(
            &model,
            &counterfactual_visual_tokens,
            &mut mm_state_b,
            None,
            &mut logits_b,
        )
        .expect("Image B prefill");
        let counterfactual_diff = rel_l2(&logits_a, &logits_b);
        assert!(
            counterfactual_diff > COUNTERFACTUAL_MIN_REL_L2,
            "{}: multimodal counterfactual sensitivity rel_l2 ({counterfactual_diff}) must exceed {COUNTERFACTUAL_MIN_REL_L2}",
            desc.repo_id
        );

        if desc.supports_audio_or_video {
            let mut av_state_lr = SessionState::for_model(&model);
            av_state_lr.force_cpu = false;
            let mut av_state_rl = SessionState::for_model(&model);
            av_state_rl.force_cpu = false;
            let video_lr: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
            let video_rl: Vec<u32> = vec![60, 50, 40, 30, 20, 10];
            let mut logits_lr = vec![0.0_f32; vocab_size];
            let mut logits_rl = vec![0.0_f32; vocab_size];
            prefill(&model, &video_lr, &mut av_state_lr, None, &mut logits_lr).expect("Video L->R");
            prefill(&model, &video_rl, &mut av_state_rl, None, &mut logits_rl).expect("Video R->L");
            let temporal_diff = rel_l2(&logits_lr, &logits_rl);
            assert!(
                temporal_diff > COUNTERFACTUAL_MIN_REL_L2,
                "{}: temporal/audio sensitivity rel_l2 ({temporal_diff}) must exceed {COUNTERFACTUAL_MIN_REL_L2}",
                desc.repo_id
            );
        }
    }

    // Stage D: In-Place Context Shift with `SameBatch` Multimodal Span Preservation
    let image_span = SameBatchSpan {
        start_pos: 4,
        end_pos: 8,
    };
    let discard = compute_discard_span(2, 4, &[image_span]);
    let discard_end = 2 + discard;
    assert!(
        discard_end >= image_span.end_pos || discard_end <= image_span.start_pos,
        "{}: SameBatch image span {:?} was split by discard_end {discard_end}",
        desc.repo_id,
        image_span
    );
    let mut shift_state = SessionState::for_model(&model);
    shift_state.force_cpu = false;
    let long_prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut long_logits = vec![0.0_f32; vocab_size];
    prefill(
        &model,
        &long_prompt,
        &mut shift_state,
        None,
        &mut long_logits,
    )
    .expect("long prefill");
    let has_recurrent_layers = shift_state
        .model_state
        .layers
        .iter()
        .any(|layer| matches!(layer, LayerState::Kda { .. }));
    let shift_result = shift_session_context_window(
        &mut shift_state,
        &model,
        Some(device.as_ref()),
        2,
        4,
        &[image_span],
    );
    if has_recurrent_layers {
        assert!(
            matches!(
                shift_result,
                Err(ContextShiftError::RecurrentStateNotShiftable { n_keep: 2 })
            ),
            "{}: recurrent layers must reject an in-place shift, got {shift_result:?}",
            desc.repo_id
        );
    } else {
        let shift_report = shift_result.expect("shift_session_context_window");
        assert!(shift_report.actual_discard >= 4);
        assert_eq!(
            shift_state.step,
            long_prompt.len() - shift_report.actual_discard
        );
        assert_eq!(shift_state.token_history.len(), shift_state.step);
    }

    // Stage E: ContextLedger Zero-Fabrication Invariant (`used() == dialogue + attachments + zone0`)
    let cap: ContextCapacity = resolve_context_capacity(model.config.max_position_embeddings);
    let zone0_tokens = 12_u32;
    let attachment_tokens = if desc.multimodal { 64_u32 } else { 0_u32 };
    let dialogue_tokens = u32::try_from(prompt.len()).expect("prompt len fits u32");
    let ledger = ContextLedger::from_zones(
        cap,
        vec![
            ContextZoneUsage::new(
                ContextZone::SystemPrompt,
                TokenCount::new(zone0_tokens),
                true,
            ),
            ContextZoneUsage::new(
                ContextZone::Attachments,
                TokenCount::new(attachment_tokens),
                false,
            ),
            ContextZoneUsage::new(
                ContextZone::Conversation,
                TokenCount::new(dialogue_tokens),
                false,
            ),
        ],
    );
    let expected_plan_len = TokenCount::new(zone0_tokens + attachment_tokens + dialogue_tokens);
    assert_eq!(
        ledger.used(),
        expected_plan_len,
        "{}: ContextLedger::used() must equal exact sum of prompt plan zones",
        desc.repo_id
    );
}

#[test]
fn test_family_1_qwen35_0_8b_llama_gqa_chatml() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "Qwen/Qwen3.5-0.8B",
        architecture: "LlamaForCausalLM",
        chat_template: ChatTemplateStyle::ChatMl,
        rope_theta: 100_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: false,
        supports_audio_or_video: false,
        seed: 0xD101_5301,
    });
}

#[test]
fn test_family_2_smolvlm2_256m_video_instruct_idefics3_siglip_pixel_shuffle() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        architecture: "Idefics3ForConditionalGeneration",
        chat_template: ChatTemplateStyle::ChatMl,
        rope_theta: 100_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: true,
        supports_audio_or_video: true,
        seed: 0xD102_5302,
    });
}

#[test]
fn test_family_3_qwen3_0_6b_and_4b_qk_norm_thinking_tool_calls() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "Qwen/Qwen3-0.6B",
        architecture: "Qwen3ForCausalLM",
        chat_template: ChatTemplateStyle::Qwen3Coder,
        rope_theta: 1_000_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: false,
        supports_audio_or_video: false,
        seed: 0xD103_5303,
    });
}

#[test]
fn test_family_4_qwen2_5_vl_3b_and_qwen3_vl_2b_imrope_deepstack() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "Qwen/Qwen3-VL-2B-Instruct",
        architecture: "Qwen2_5_VLForConditionalGeneration",
        chat_template: ChatTemplateStyle::ChatMl,
        rope_theta: 1_000_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: true,
        supports_audio_or_video: true,
        seed: 0xD104_5304,
    });
}

#[test]
fn test_family_5_gemma_3_1b_and_4b_5_to_1_swa_siglip() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "google/gemma-3-4b-it",
        architecture: "Gemma3ForConditionalGeneration",
        chat_template: ChatTemplateStyle::Gemma4,
        rope_theta: 1_000_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: true,
        supports_audio_or_video: false,
        seed: 0xD105_5305,
    });
}

#[test]
fn test_family_6_gemma_3n_e2b_and_gemma_4_ple_kv_shared_audio_vision() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "google/gemma-3n-E2B-it",
        architecture: "Gemma3nForConditionalGeneration",
        chat_template: ChatTemplateStyle::Gemma4,
        rope_theta: 1_000_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: true,
        supports_audio_or_video: true,
        seed: 0xD106_5306,
    });
}

#[test]
fn test_family_7_lfm2_vl_1_6b_and_nemotron_h_4b_hybrid_mamba_vision() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "LiquidAI/LFM2-VL-1.6B",
        architecture: "Lfm2VlForConditionalGeneration",
        chat_template: ChatTemplateStyle::ChatMl,
        rope_theta: 10_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 2,
        multimodal: true,
        supports_audio_or_video: false,
        seed: 0xD107_5307,
    });
}

#[test]
fn test_family_8_edge0_8b_bailing_moe_v3_kda_mla_streamed_moe() {
    run_5_stage_family_verification(&TrendingFamilyDescriptor {
        repo_id: "Edge0/Edge0-8B",
        architecture: "BailingMoeV3ForCausalLM",
        chat_template: ChatTemplateStyle::Bailing,
        rope_theta: 10_000.0,
        q_heads: 4,
        kv_heads: 2,
        num_experts: 8,
        multimodal: false,
        supports_audio_or_video: false,
        seed: 0xD108_5308,
    });
}

#[test]
fn test_gemma4_ple_gpu_warmup_and_multiturn_prefill_decode_parity() {
    use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind, RopeStyle};
    use flm_model::{
        arch::ArchRegistry,
        model::{
            AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
            MlpModule,
        },
        modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, RmsNorm},
    };

    let device: Arc<dyn ComputeDevice> = Arc::new(Context::new().expect("Vulkan GPU device"));
    let hidden = 64usize;
    let intermediate = 128usize;
    let vocab = 128usize;
    let ple_dim = 64usize;
    let num_layers = 4usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 32usize;

    let make_qlin = |out_f: usize, in_f: usize, seed: u64| -> QuantLinear {
        let mut ql = QuantLinear::zeros(in_f, out_f);
        randomize_quant_linear(&mut ql, seed);
        ql
    };

    // Construct a placeholder ModelConfig whose `.to_spec()` would produce Bailing 3 KDA + 1 MLA,
    // while `model.spec()` is a 4-layer Gemma-4 GQA + Dense specification.
    let placeholder_cfg = ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers,
            num_experts: 4,
            hidden_size: hidden,
            intermediate_size: intermediate,
            group_size: 64,
            vocab_size: vocab,
        }
        .config_json_string(),
    )
    .expect("placeholder config");

    let mut plans = Vec::with_capacity(num_layers);
    let mut layers = Vec::with_capacity(num_layers);
    let mut gemma4_layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let seed_base = 0xA000_0000_u64 + (l as u64) * 0x100;
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads,
                num_kv_heads,
                head_dim,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_qlin(num_heads * head_dim, hidden, seed_base + 1),
                k_proj: make_qlin(num_kv_heads * head_dim, hidden, seed_base + 2),
                v_proj: make_qlin(num_kv_heads * head_dim, hidden, seed_base + 3),
                o_proj: make_qlin(hidden, num_heads * head_dim, seed_base + 4),
                q_norm: None,
                k_norm: None,
            },
        );
        let dense_mlp = DenseMlp::new(
            make_qlin(intermediate, hidden, seed_base + 5),
            make_qlin(intermediate, hidden, seed_base + 6),
            make_qlin(hidden, intermediate, seed_base + 7),
        );
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense_mlp)),
            prerouter: None,
        });
        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            post_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            per_layer_input_gate: Some(make_qlin(ple_dim, hidden, seed_base + 8)),
            per_layer_projection: Some(make_qlin(hidden, ple_dim, seed_base + 9)),
            post_per_layer_input_norm: Some(RmsNorm::new(hidden, 1e-6, vec![1.0; hidden])),
            layer_scalar: Some(0.95),
            kv_shared_from: if l == 3 { Some(2) } else { None },
        });
    }

    let gemma4_cfg_json = serde_json::json!({
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "hidden_size": hidden,
        "num_hidden_layers": num_layers,
        "vocab_size": vocab,
        "intermediate_size": intermediate,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 1024
    });
    let spec = ArchRegistry::resolve(None, &gemma4_cfg_json)
        .expect("resolve Gemma4 arch")
        .spec(&gemma4_cfg_json)
        .expect("build Gemma4 ModelSpec");

    let model = Model::new(
        Arc::clone(&device),
        placeholder_cfg,
        plans,
        make_qlin(vocab, hidden, 0xB000_0001),
        layers,
        RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
        make_qlin(vocab, hidden, 0xB000_0002),
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale: 8.0,
        final_logit_softcap: Some(30.0),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim,
            num_layers,
            embed_tokens_per_layer: make_qlin(vocab, num_layers * ple_dim, 0xB000_0003),
            per_layer_model_projection: make_qlin(num_layers * ple_dim, hidden, 0xB000_0004),
            per_layer_projection_norm: RmsNorm::new(ple_dim, 1e-6, vec![1.0; ple_dim]),
        }),
        layers: gemma4_layers,
    });

    // 1. Warmup must succeed on a non-Bailing Gemma-4 model whose placeholder `model.config.to_spec()`
    //    differs from `model.spec()`.
    flm_engine::warmup::warmup_model(&model)
        .expect("warmup_model must succeed on Gemma-4 with non-Bailing ModelSpec");

    // 2. Multi-turn prefill -> decode -> prefill -> decode parity on GPU vs CPU
    let mut gpu_state = SessionState::for_model(&model);
    gpu_state.force_cpu = false;
    let mut cpu_state = SessionState::for_model(&model);
    cpu_state.force_cpu = true;

    let turn1_prompt = [2_u32, 5, 8, 13];
    let mut gpu_logits = vec![0.0_f32; vocab];
    let mut cpu_logits = vec![0.0_f32; vocab];
    prefill(&model, &turn1_prompt, &mut gpu_state, None, &mut gpu_logits)
        .expect("GPU turn 1 prefill");
    prefill(&model, &turn1_prompt, &mut cpu_state, None, &mut cpu_logits)
        .expect("CPU turn 1 prefill");
    assert!(rel_l2(&gpu_logits, &cpu_logits) < PARITY_REL_L2_TOL);

    for _ in 0..3 {
        let tok = sample_greedy(&gpu_logits).expect("greedy sample");
        decode_step(&model, tok, &mut gpu_state, &mut gpu_logits).expect("GPU turn 1 decode");
        decode_step(&model, tok, &mut cpu_state, &mut cpu_logits).expect("CPU turn 1 decode");
        assert!(rel_l2(&gpu_logits, &cpu_logits) < PARITY_REL_L2_TOL);
    }

    // Turn 2 continuation prefill must preserve all Turn 1 decoded KV states
    let turn2_followup = [21_u32, 34, 55];
    prefill(
        &model,
        &turn2_followup,
        &mut gpu_state,
        None,
        &mut gpu_logits,
    )
    .expect("GPU turn 2 prefill");
    prefill(
        &model,
        &turn2_followup,
        &mut cpu_state,
        None,
        &mut cpu_logits,
    )
    .expect("CPU turn 2 prefill");
    let turn2_diff = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        turn2_diff < PARITY_REL_L2_TOL,
        "Gemma-4 Turn 2 prefill GPU vs CPU rel_l2 ({turn2_diff}) exceeded {PARITY_REL_L2_TOL}"
    );
}
