// verification-level: V5
//! Wave-optimization V5 integration suite for `flm-engine`, `flm-model`, and `flm-stream`:
//! 1. Multi-session / multi-LoRA `DecodeReplayCache` per-`gpu_ptr` isolation and `MlpModule::Moe`
//!    `LoRA` digest & base-weight stripping.
//! 2. `speculative::gpu_verify` quantization scheme & group-size safety (`Affine4` 32/64/96/128 vs
//!    `Affine8` / `KquantRawMat` single-copy `w_q` deduplication) and `resolve_model_matmul_plans`.
//! 3. Multimodal prefill text-only `embedding_multiplier` & Gemma-4 `embed_scale` scaling on CPU
//!    and Vulkan GPU (`as_any().is::<CpuDevice>()`), plus pre-allocation `max_position_embeddings`
//!    rejection.
//! 4. `SessionState` `Drop` cleanup, `PrefetchCoordinator` `Drop` session unpinning, and
//!    `UploadTimelineGate` / `IoPool` contiguous frontier progression after batch abort recovery.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::{Arc, RwLock};

use flm_common::{DType, Error, ExpertId, LayerIdx, Result, SlotId, WeightScheme};
use flm_engine::{
    SessionState,
    control_vector::ControlVectorBuffer,
    decode::{
        decode_step,
        replay::{
            decode_replay_invalidations_total, dispatches_recorded_last_step,
            effective_adapter_digest_fast, reset_decode_replay_cache,
            reset_decode_replay_invalidations_total, set_decode_replay_enabled,
            set_session_active_adapter,
        },
    },
    prefill::{
        assemble_prompt_plan_embeddings, assemble_prompt_plan_embeddings_gpu,
        gpu_multimodal_assemble_call_count, prefill_plan_with_media,
    },
    sampling::SamplingOptions,
    speculative::gpu_verify::{affine4_qmm_small_m_group_size, can_single_submit_linear},
    state::resolve_model_matmul_plans,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    AttentionModule, MlpModule, Model, ModelConfig,
    model::{
        Gemma4LayerExt, Gemma4ModelExt,
        graph_weights::{DeviceQuantWeights, GraphWeights, TensorRole, WeightRef},
    },
    modules::{
        QuantLinear, RepackedTiles,
        linear::KquantRawMat,
        lora::{LoraDelta, PagedExpertLoraBank},
        norm::RmsNorm,
    },
};
use flm_ops::{CpuDevice, KernelRegistry, registry::MatmulProjectionKind, tensor::GpuTensor};
use flm_quant::{Affine8QuantizedMat, BYTES_PER_U32, QK_K};
use flm_safetensors::{DeclaredTensor, GgufTensorType, SafeTensors, SafeTensorsWriter};
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, Priority, ResidencyManager, SlotPool, StreamOptions,
    Ticket, UploadTimelineGate, VulkanSlotPool,
};
use flm_testkit::max_abs_diff;
use flm_tokenizer::{
    MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
    PromptPlan,
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const TINY_HYBRID_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"hidden_size":64,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":512,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"rope_theta":10000.0,"full_attention_interval":2,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_value_head_dim":32}}"#;
const TINY_GEMMA_JSON: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"vocab_size":128,"max_position_embeddings":64,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;
const TINY_MOE_JSON: &str = r#"{"architectures":["BailingMoeV3ForCausalLM"],"attention_dropout":0.0,"embedding_dropout":0.0,"eos_token_id":2,"expert_swiglu_limit_list":null,"first_k_dense_replace":0,"gated_attention_proj_granularity_type":"head_wise","group_norm_size":1,"head_dim":128,"hidden_act":"silu","hidden_size":256,"intermediate_size":256,"kda_lower_bound":-5,"kda_safe_gate":true,"kv_lora_rank":64,"layer_group_size":0,"linear_silu":true,"max_position_embeddings":256,"max_window_layers":2,"moe_intermediate_size":128,"moe_router_enable_expert_bias":true,"moe_shared_expert_intermediate_size":128,"mtp_loss_scaling_factor":0,"mtp_use_kda":false,"n_group":8,"no_kda_lora":true,"norm_topk_prob":true,"num_attention_heads":2,"num_experts":16,"num_experts_per_tok":4,"num_hidden_layers":1,"num_key_value_heads":2,"num_kv_heads_for_linear_attn":0,"num_nextn_predict_layers":0,"num_shared_experts":1,"output_dropout":0.0,"output_router_logits":false,"pad_token_id":1,"partial_rotary_factor":0.5,"q_lora_rank":64,"qk_head_dim":192,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"rms_norm_eps":1e-06,"rope_interleave":true,"rope_parameters":{"partial_rotary_factor":0.5,"rope_theta":10000.0,"rope_type":"default"},"rope_theta":10000.0,"rotary_dim":64,"routed_scaling_factor":2.5,"router_dtype":"fp32","scale_router_input":false,"score_function":"sigmoid","scoring_func":"sigmoid","seq_aux":true,"share_expert_swiglu_limit_list":null,"short_conv_kernel_size":4,"tie_word_embeddings":false,"topk_group":4,"topk_method":"noaux_tc","up_proj_norm":false,"use_bias":false,"use_cache":false,"use_kda_lora":false,"use_mla_nope":false,"use_nGPT":false,"use_qk_norm":true,"use_qkv_bias":false,"v_head_dim":128,"value_norm":false,"vocab_size":128,"pregate_enabled":false}"#;

const SEED_REPLAY: u64 = 0x5EED_9001;
const SEED_MM: u64 = 0x5EED_9002;
const SEED_MOE_LORA: u64 = 0x5EED_9003;
const TEST_EMBED_SCALE: f32 = 8.0;
const PARITY_TOL: f32 = 5e-3;
const MIN_SCALE_SIGNAL_DELTA: f32 = 0.05;
const MEDIA_DIGEST: [u8; 32] = [0x42; 32];

fn attach_head_lora(model: &mut Model, scale: f32, bias_tok: usize) -> Result<()> {
    let d = model.config.hidden_size;
    let v = model.config.vocab_size;
    let lora_a: Vec<f32> = (0..(4 * d))
        .map(|i| if i % 2 == 0 { 0.25_f32 } else { -0.2_f32 })
        .collect();
    let mut lora_b = vec![0.0_f32; v * 4];
    lora_b[bias_tok * 4] = 0.75;
    model.lm_head_lora = Some(LoraDelta::new_with_scale(
        "lm_head", d, v, scale, lora_a, lora_b,
    )?);
    Ok(())
}

#[test]
fn test_multi_session_decode_replay_isolation_and_moe_lora_digest() -> Result<()> {
    let vk_ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().map_err(|e| Error::Compute(format!("Vulkan context init: {e}")))?);
    let cfg = ModelConfig::from_json_str(TINY_HYBRID_JSON)?;
    let model_base = build_seeded_random_model(Arc::clone(&vk_ctx), &cfg, SEED_REPLAY);

    let mut model_lora_a = model_base.rebind_context(Arc::clone(&vk_ctx));
    model_lora_a.cached_kernels = Arc::clone(&model_base.cached_kernels);
    model_lora_a.lora_base_graph_weights = Some(Arc::downgrade(&model_base.cached_graph_weights));
    attach_head_lora(&mut model_lora_a, 1.5, 19)?;

    let mut model_lora_b = model_base.rebind_context(Arc::clone(&vk_ctx));
    model_lora_b.cached_kernels = Arc::clone(&model_base.cached_kernels);
    model_lora_b.lora_base_graph_weights = Some(Arc::downgrade(&model_base.cached_graph_weights));
    attach_head_lora(&mut model_lora_b, 2.25, 37)?;

    set_session_active_adapter(None);
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let mut sess_a = SessionState::for_model(&model_base);
    sess_a.ensure_gpu_capacity(&model_lora_a, 64)?;
    sess_a.set_sampling_options(SamplingOptions::greedy());

    let mut sess_b = SessionState::for_model(&model_base);
    sess_b.ensure_gpu_capacity(&model_lora_b, 256)?;
    sess_b.set_sampling_options(SamplingOptions::greedy());

    let mut logits_a = vec![0.0_f32; cfg.vocab_size];
    let mut logits_b = vec![0.0_f32; cfg.vocab_size];

    // Step 1 on both interleaved sessions: initial captures, zero invalidations.
    decode_step(&model_lora_a, 11, &mut sess_a, &mut logits_a)?;
    assert!(dispatches_recorded_last_step() > 0);
    decode_step(&model_lora_b, 23, &mut sess_b, &mut logits_b)?;
    assert!(dispatches_recorded_last_step() > 0);
    assert_eq!(
        decode_replay_invalidations_total(),
        0,
        "interleaving two sessions with distinct adapters/policies/KV capacities must not invalidate each other"
    );

    // Step 2 interleaved: BOTH sessions hit secondary replay with 0 host dispatches!
    decode_step(&model_lora_a, 13, &mut sess_a, &mut logits_a)?;
    assert_eq!(dispatches_recorded_last_step(), 0);
    decode_step(&model_lora_b, 29, &mut sess_b, &mut logits_b)?;
    assert_eq!(dispatches_recorded_last_step(), 0);
    assert_eq!(decode_replay_invalidations_total(), 0);

    // Switch sess_a from model_lora_a -> model_base: invalidates ONLY sess_a; sess_b stays warm!
    decode_step(&model_base, 17, &mut sess_a, &mut logits_a)?;
    assert_eq!(decode_replay_invalidations_total(), 1);
    decode_step(&model_lora_b, 31, &mut sess_b, &mut logits_b)?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "sess_a adapter rebind must not evict sess_b's cached secondary command buffer"
    );

    // Verify MlpModule::Moe shared LoRA + paged_lora_bank are reflected in effective_adapter_digest_fast.
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let moe_cfg = ModelConfig::from_json_str(TINY_MOE_JSON)?;
    let mut moe_model = build_seeded_random_model(Arc::clone(&cpu_dev), &moe_cfg, SEED_MOE_LORA);
    assert_eq!(effective_adapter_digest_fast(&moe_model), [0_u8; 32]);

    if let MlpModule::Moe(ref mut moe) = moe_model.layers[0].mlp {
        let in_f = moe.shared_gate_proj.in_features;
        let out_f = moe.shared_gate_proj.out_features;
        assert!(
            matches!(
                LoraDelta::new_with_scale(
                    "layers.0.mlp.shared_expert.gate_proj",
                    in_f,
                    out_f,
                    1.5,
                    vec![0.1_f32; 4 * in_f],
                    vec![0.2_f32; out_f * 4],
                ),
                Err(Error::Tensor(_))
            ),
            "shared_expert target string must be rejected by LoraDelta::validate_target"
        );
        moe.shared_gate_lora = Some(LoraDelta::new_with_scale(
            "layers.0.mlp.gate_proj",
            in_f,
            out_f,
            1.5,
            vec![0.1_f32; 4 * in_f],
            vec![0.2_f32; out_f * 4],
        )?);
    } else {
        return Err(Error::Config(
            "expected MlpModule::Moe on layer 0".to_owned(),
        ));
    }
    let d_shared = effective_adapter_digest_fast(&moe_model);
    assert_ne!(
        d_shared, [0_u8; 32],
        "MoE shared_gate_lora must produce a non-zero zero-alloc LoRA digest"
    );

    if let MlpModule::Moe(ref mut moe) = moe_model.layers[0].mlp {
        let router_lora = LoraDelta::new_with_scale(
            "layers.0.mlp.gate",
            moe.hidden_size,
            moe.num_experts,
            1.0,
            vec![0.05_f32; 4 * moe.hidden_size],
            vec![0.05_f32; moe.num_experts * 4],
        )?;
        moe.paged_lora_bank = Some(PagedExpertLoraBank {
            layer_idx: 0,
            hidden_size: moe.hidden_size,
            num_experts: moe.num_experts,
            top_k: moe.top_k,
            router_gate_lora: router_lora,
            expert_adapters: Vec::new(),
        });
    }
    let d_bank = effective_adapter_digest_fast(&moe_model);
    assert_ne!(
        d_bank, d_shared,
        "attaching MoE paged_lora_bank must change effective_adapter_digest_fast"
    );

    let base_gw = moe_model.ensure_graph_weights()?;
    let overlay_gw = GraphWeights::upload_lora_overlay(&base_gw, &moe_model)?;
    assert_eq!(overlay_gw.layer_count(), moe_model.layers.len());
    Ok(())
}

#[test]
fn test_gpu_verify_scheme_safety_kquant_single_copy_and_matmul_plans() -> Result<()> {
    let vk_ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().map_err(|e| Error::Compute(format!("Vulkan context init: {e}")))?);
    let kernels = KernelRegistry::new(Arc::clone(&vk_ctx))?;

    // 1. Affine4 with group_size = 96 (multiple of 32, non-64) preserves exact 96 group size in
    //    qmm_small_m dispatch while GraphWeights upload enforces compiled 64-group decode kernels.
    let lin_g64 = QuantLinear::zeros_with_group_size(192, 64, 64);
    let dev_a4 = DeviceQuantWeights::upload(
        vk_ctx.as_ref(),
        &lin_g64,
        WeightRef::model(TensorRole::LmHead),
    )?;
    let lin_g96 = QuantLinear::zeros_with_group_size(192, 64, 96);
    let g96_upload_err = DeviceQuantWeights::upload(
        vk_ctx.as_ref(),
        &lin_g96,
        WeightRef::model(TensorRole::LmHead),
    )
    .expect_err("GraphWeights decode upload must reject non-64 Affine4 group_size");
    assert!(g96_upload_err.to_string().contains("group size 96"));
    assert_eq!(affine4_qmm_small_m_group_size(&lin_g96, &dev_a4), Some(96));
    assert!(can_single_submit_linear(&lin_g96, &dev_a4, &kernels, 4));

    // 2. Affine8 projection must return None from affine4_qmm_small_m_group_size.
    let a8_mat = Affine8QuantizedMat {
        w_q: vec![0x0102_0304_u32; (64_usize * 64).div_euclid(BYTES_PER_U32)],
        scales: vec![0.125_f32; 64 * 2],
        biases: vec![0.0_f32; 64 * 2],
        scales_f16: vec![0_u16; 64 * 2],
        biases_f16: vec![0_u16; 64 * 2],
        out_features: 64,
        in_features: 64,
        group_size: 32,
    };
    let lin_a8 = QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(a8_mat));
    let dev_a8 = DeviceQuantWeights::upload(
        vk_ctx.as_ref(),
        &lin_a8,
        WeightRef::model(TensorRole::LmHead),
    )?;
    assert_eq!(affine4_qmm_small_m_group_size(&lin_a8, &dev_a8), None);

    // 3. KquantRawMat deduplication: stores single w_q Vec<u32> + raw_byte_len (no 2x raw_bytes Vec<u8>)
    //    and is rejected by can_single_submit_linear so it never routes into 4-bit qmm_small_m.
    let q4k_row_bytes = 144_usize;
    let out_rows = 4_usize;
    let raw_q4k: Vec<u8> = (0..(out_rows * q4k_row_bytes))
        .map(|i| match u8::try_from(i % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();
    let w_q = flm_ops::kernels::qmv_kquant::kquant_bytes_to_words(&raw_q4k);
    let kq_mat = KquantRawMat {
        ggml_type: GgufTensorType::Q4K,
        scheme: WeightScheme::Q4K,
        raw_byte_len: raw_q4k.len(),
        w_q: flm_model::modules::linear::KquantWords::Owned { words: w_q.into() },
        out_features: out_rows,
        in_features: QK_K,
    };
    assert_eq!(kq_mat.raw_bytes(), raw_q4k.as_slice());
    let kq_tiles = RepackedTiles::Kquant(kq_mat);
    assert_eq!(kq_tiles.storage_bytes(), raw_q4k.len());
    let lin_kq = QuantLinear::from_repacked_tiles(kq_tiles);
    let dev_kq = DeviceQuantWeights::upload(
        vk_ctx.as_ref(),
        &lin_kq,
        WeightRef::model(TensorRole::LmHead),
    )?;
    assert!(!can_single_submit_linear(&lin_kq, &dev_kq, &kernels, 4));

    // 4. resolve_model_matmul_plans uses real QuantLinear::weight_scheme() rather than hardcoded Affine4.
    let cfg = ModelConfig::from_json_str(TINY_GEMMA_JSON)?;
    let mut model = build_seeded_random_model(Arc::clone(&vk_ctx), &cfg, SEED_MM);
    let groups_per_row = cfg.hidden_size.div_euclid(32);
    let head_a8 = Affine8QuantizedMat {
        w_q: vec![0_u32; (cfg.vocab_size * cfg.hidden_size).div_euclid(BYTES_PER_U32)],
        scales: vec![0.1_f32; cfg.vocab_size * groups_per_row],
        biases: vec![0.0_f32; cfg.vocab_size * groups_per_row],
        scales_f16: vec![0_u16; cfg.vocab_size * groups_per_row],
        biases_f16: vec![0_u16; cfg.vocab_size * groups_per_row],
        out_features: cfg.vocab_size,
        in_features: cfg.hidden_size,
        group_size: 32,
    };
    model.lm_head = QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(head_a8));
    let expected_head_plan = kernels.matmul_plan(1, WeightScheme::Affine8 { group: 32 });
    let plan_table = resolve_model_matmul_plans(&model, &kernels);
    assert_eq!(
        plan_table.get_for_m(None, MatmulProjectionKind::LmHead, 1),
        Some(expected_head_plan)
    );
    Ok(())
}

#[test]
fn test_multimodal_prefill_scales_text_only_and_checks_max_positions_before_gpu_alloc() -> Result<()>
{
    let vk_ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().map_err(|e| Error::Compute(format!("Vulkan context init: {e}")))?);
    let cpu_ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cfg = ModelConfig::from_json_str(TINY_GEMMA_JSON)?;
    let hidden = cfg.hidden_size;

    let build_gemma4_pair = || -> Result<(Model, Model)> {
        let mut gpu_m = build_seeded_random_model(Arc::clone(&vk_ctx), &cfg, SEED_MM);
        let mut cpu_m = build_seeded_random_model(Arc::clone(&cpu_ctx), &cfg, SEED_MM);
        for m in [&mut gpu_m, &mut cpu_m] {
            for layer in &mut m.layers {
                if let AttentionModule::Gqa(ref mut gqa) = layer.attention {
                    gqa.q_norm = Some(RmsNorm::new(
                        gqa.head_dim,
                        1e-6,
                        vec![1.0_f32; gqa.head_dim],
                    ));
                    gqa.k_norm = Some(RmsNorm::new(
                        gqa.head_dim,
                        1e-6,
                        vec![1.0_f32; gqa.head_dim],
                    ));
                }
            }
            let layers_ext = (0..cfg.num_hidden_layers)
                .map(|_layer_idx| Gemma4LayerExt {
                    pre_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
                    post_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0_f32; hidden]),
                    kv_shared_from: None,
                    per_layer_input_gate: None,
                    per_layer_projection: None,
                    post_per_layer_input_norm: None,
                    layer_scalar: Some(1.0),
                })
                .collect();
            m.gemma4_ext = Some(Arc::new(Gemma4ModelExt {
                embed_scale: TEST_EMBED_SCALE,
                final_logit_softcap: None,
                per_layer_embed: None,
                layers: layers_ext,
            }));
        }
        Ok((gpu_m, cpu_m))
    };

    let (gpu_model, cpu_model) = build_gemma4_pair()?;
    let grid = MediaGrid::new(1, 2, 2);
    let slot = MediaSlot::new(
        MEDIA_DIGEST,
        MediaKind::Image,
        grid,
        MediaSource::StoreRef(MEDIA_DIGEST),
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..3 },
    ];
    let positions = PositionPlan::compute_mrope(&segments);
    let plan = PromptPlan::new(vec![4, 9, 15], segments, vec![slot.clone()], positions);

    let media_rows: Vec<f32> = (0..(4 * hidden))
        .map(|i| {
            let step = match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(step) * 0.037).cos() * 0.45
        })
        .collect();

    // 1. Verify CPU & GPU assembly scale text rows (0..2, 6) by 8.0 while media rows (2..6) remain 1.0x!
    let mut raw_tok4 = vec![0.0_f32; hidden];
    cpu_model
        .word_embeddings
        .embed_gather(&[4], None, &mut raw_tok4)?;

    let mut cpu_assembled = vec![0.0_f32; plan.len() * hidden];
    assemble_prompt_plan_embeddings(
        &cpu_model,
        &plan,
        &[media_rows.as_slice()],
        &mut cpu_assembled,
    )?;
    assert_eq!(
        &cpu_assembled[2 * hidden..6 * hidden],
        media_rows.as_slice(),
        "CPU multimodal assembly must NOT scale Vision/Audio media rows by embed_scale"
    );
    for (got, &raw) in cpu_assembled[..hidden].iter().zip(&raw_tok4) {
        assert!((got - raw * TEST_EMBED_SCALE).abs() <= 1e-5);
    }

    let mut gpu_sess = SessionState::for_model(&gpu_model);
    let media_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_ctx),
        flm_common::Shape::from([4, hidden]),
        &media_rows,
    )?;
    let out_h_gpu = GpuTensor::alloc_f32(
        Arc::clone(&vk_ctx),
        flm_common::Shape::from([plan.len(), hidden]),
    )?;
    assemble_prompt_plan_embeddings_gpu(
        &gpu_model,
        &plan,
        &[&media_gpu],
        &out_h_gpu,
        &mut gpu_sess,
    )?;
    let gpu_assembled = out_h_gpu.read_f32()?;
    assert!(
        max_abs_diff(&cpu_assembled, &gpu_assembled) <= 1e-5,
        "GPU multimodal assembly must match CPU text-only scaling + verbatim media rows"
    );

    // 2. End-to-end Gemma-4 multimodal prefill GPU vs exact-f32 CPU parity (and non-vacuous vs buggy 8x media).
    let mut gpu_prefill_sess = SessionState::for_model(&gpu_model);
    let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
    prefill_plan_with_media(
        &gpu_model,
        &plan,
        &[media_rows.as_slice()],
        &mut gpu_prefill_sess,
        None,
        &mut gpu_logits,
    )?;

    let mut cpu_prefill_sess = SessionState::for_model(&cpu_model);
    let mut cpu_logits = vec![0.0_f32; cfg.vocab_size];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        prefill_plan_with_media(
            &cpu_model,
            &plan,
            &[media_rows.as_slice()],
            &mut cpu_prefill_sess,
            None,
            &mut cpu_logits,
        )
    })?;
    let diff = max_abs_diff(&gpu_logits, &cpu_logits);
    assert!(
        diff <= PARITY_TOL,
        "Gemma-4 multimodal GPU prefill must match exact-f32 CPU reference: max_diff={diff}"
    );

    let scaled_media: Vec<f32> = media_rows.iter().map(|v| v * TEST_EMBED_SCALE).collect();
    let mut wrong_sess = SessionState::for_model(&cpu_model);
    let mut wrong_logits = vec![0.0_f32; cfg.vocab_size];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        prefill_plan_with_media(
            &cpu_model,
            &plan,
            &[scaled_media.as_slice()],
            &mut wrong_sess,
            None,
            &mut wrong_logits,
        )
    })?;
    assert!(
        max_abs_diff(&cpu_logits, &wrong_logits) > MIN_SCALE_SIGNAL_DELTA,
        "scaling media rows by embed_scale must produce a non-vacuous logit divergence"
    );

    // 3. Oversized PromptPlan (> max_position_embeddings = 64) must fail BEFORE allocating/assembling GPU embeddings!
    let big_segs = vec![
        PlanSegment::Repeat { id: 3, count: 65 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
    ];
    let big_pos = PositionPlan::compute_mrope(&big_segs);
    let big_plan = PromptPlan::new(Vec::new(), big_segs, vec![slot], big_pos);
    let assemble_before = gpu_multimodal_assemble_call_count();
    let mut over_sess = SessionState::for_model(&gpu_model);
    let mut over_logits = vec![0.0_f32; cfg.vocab_size];
    let over_res = prefill_plan_with_media(
        &gpu_model,
        &big_plan,
        &[media_rows.as_slice()],
        &mut over_sess,
        None,
        &mut over_logits,
    );
    match over_res {
        Ok(()) => {
            return Err(Error::Compute(
                "PromptPlan exceeding max_position_embeddings must fail".to_owned(),
            ));
        }
        Err(err) => {
            assert_ne!(err.to_string(), "");
        }
    }
    assert_eq!(
        gpu_multimodal_assemble_call_count(),
        assemble_before,
        "ensure_within_max_positions must run before assemble_prompt_plan_embeddings_gpu"
    );
    Ok(())
}

#[test]
fn test_session_drop_cleanup_coordinator_unpin_and_timeline_gate_abort_recovery() -> Result<()> {
    let cpu_ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cfg = ModelConfig::from_json_str(TINY_GEMMA_JSON)?;
    let model = build_seeded_random_model(Arc::clone(&cpu_ctx), &cfg, SEED_MM);
    let kernels = KernelRegistry::new(Arc::clone(&cpu_ctx))?;

    // Build an in-memory SafeTensors control-vector archive (`direction.0`).
    let mut cv_tmp = tempfile::NamedTempFile::new().map_err(Error::Io)?;
    let dir0_floats = vec![0.125_f32; cfg.hidden_size];
    let dir0_bytes: &[u8] = bytemuck::cast_slice(&dir0_floats);
    let mut writer = SafeTensorsWriter::new(
        cv_tmp.as_file_mut(),
        vec![DeclaredTensor {
            name: "direction.0".to_owned(),
            dtype: DType::F32,
            shape: flm_common::Shape::from([cfg.hidden_size]),
            byte_len: dir0_bytes.len() as u64,
        }],
        std::collections::BTreeMap::new(),
    )?;
    writer.write_tensor("direction.0", dir0_bytes)?;
    let _receipt = writer.finish()?;
    let cv_file_bytes = std::fs::read(cv_tmp.path()).map_err(Error::Io)?;
    let cv_buf = Arc::new(ControlVectorBuffer::from_bytes_scaled(
        &[(&cv_file_bytes, 1.0)],
        cfg.num_hidden_layers,
        cfg.hidden_size,
        None,
    )?);

    // Shared ResidencyManager + PrefetchCoordinator + SessionState drop cleanup.
    let shared_res = Arc::new(RwLock::new(ResidencyManager::new(16)));
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(16, 64)
            .map_err(|e| Error::Compute(format!("host slot pool: {e}")))?,
    );
    let pinned_id: u64;
    {
        let mut sess = SessionState::for_model(&model);
        pinned_id = sess.session_pin_id;
        sess.set_control_vectors(Some(Arc::clone(&cv_buf)));
        assert!(sess.control_vectors().is_some());
        let _plans = sess.ensure_cached_matmul_plans(&model, &kernels);
        assert!(sess.cached_matmul_plans().is_some());

        let local_res = ResidencyManager::new(16);
        let opts = StreamOptions {
            slots: 16,
            ..StreamOptions::default()
        };
        let mut coord =
            PrefetchCoordinator::with_optional_io(local_res, None, Arc::clone(&slot_pool), &opts);
        coord.set_shared_residency(Arc::clone(&shared_res), pinned_id);

        let ticket = coord
            .residency_mut()
            .request_single(LayerIdx::new(0), ExpertId::new(2), Priority::High)
            .map_err(|e| Error::Compute(format!("request_single: {e}")))?
            .ok_or_else(|| Error::Compute("expected loading ticket".to_owned()))?;
        coord.residency_mut().complete_ticket(ticket);
        coord.pin_for_session(pinned_id, LayerIdx::new(0), ExpertId::new(2));
        assert_eq!(
            shared_res
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .num_pinned(),
            1
        );
        sess.coordinator = Some(coord);
    }

    assert_eq!(
        shared_res
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .num_pinned(),
        0,
        "dropping SessionState / PrefetchCoordinator must release all per-session pins in shared_residency"
    );
    let mut probe_sess = SessionState::for_model(&model);
    probe_sess.session_pin_id = pinned_id;
    assert!(
        probe_sess.control_vectors().is_none(),
        "dropping SessionState must remove its SESSION_CONTROL_VECTORS entry"
    );
    assert!(
        probe_sess.cached_matmul_plans().is_none(),
        "dropping SessionState must remove its SESSION_MATMUL_PLANS entry"
    );

    // UploadTimelineGate + IoPool contiguous frontier progression across abort & recovery!
    let mut non_empty_hdr =
        br#"{"dummy":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#.to_vec();
    while !non_empty_hdr.len().is_multiple_of(8) {
        non_empty_hdr.push(b' ');
    }
    let mut st_img = (non_empty_hdr.len() as u64).to_le_bytes().to_vec();
    st_img.extend_from_slice(&non_empty_hdr);
    st_img.extend_from_slice(&[0_u8; 4]);
    let st = SafeTensors::from_bytes(&st_img)?;
    let store = Arc::new(ExpertStore::new(Arc::new(st)));
    let io_pool = IoPool::new(store, slot_pool, 0);
    let gate = Arc::new(UploadTimelineGate::new_host());
    io_pool.attach_upload_gate(Arc::clone(&gate));

    // Batch 1 fails (missing expert tensors in non-empty store -> TaskState::Failed in inline submit_batch)!
    let fail_ticket = Ticket::with_priority(
        1,
        LayerIdx::new(0),
        ExpertId::new(0),
        SlotId::new(0),
        Priority::High,
    );
    io_pool
        .submit_batch(&[fail_ticket])
        .map_err(|e| Error::Compute(format!("submit_batch fail_ticket: {e}")))?;
    assert_eq!(gate.aborted_target(), 1);
    assert_eq!(gate.current_value(), 0);

    // Batch 2 (target = 2) and Batch 3 (target = 3) on UploadTimelineGate:
    // Batch 2 lands while Batch 1 is still aborted -> stays gated at 0 until release_aborted_gpu_wait(1)!
    let t2 = gate.next_target_value();
    let t3 = gate.next_target_value();
    assert_eq!((t2, t3), (2, 3));
    gate.register_batch(t2, 1)
        .map_err(|e| Error::Compute(format!("register t2: {e}")))?;
    gate.register_batch(t3, 1)
        .map_err(|e| Error::Compute(format!("register t3: {e}")))?;

    let landed_early = gate
        .on_ticket_landed(t2)
        .map_err(|e| Error::Compute(format!("land t2: {e}")))?;
    assert!(
        !landed_early && gate.current_value() == 0,
        "Batch 2 must not advance timeline semaphore while Batch 1 is still unrecovered"
    );

    gate.release_aborted_gpu_wait(1);
    assert_eq!(
        gate.aborted_target(),
        0,
        "release_aborted_gpu_wait must clear aborted_target"
    );
    assert_eq!(
        gate.current_value(),
        2,
        "releasing aborted Batch 1 must immediately drain already-completed Batch 2"
    );

    let landed_t3 = gate
        .on_ticket_landed(t3)
        .map_err(|e| Error::Compute(format!("land t3: {e}")))?;
    assert!(landed_t3);
    assert_eq!(gate.current_value(), 3);
    Ok(())
}
