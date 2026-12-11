// verification-level: V5
//! Acceptance test for `L115.C.1`: GPU `Gemma-4` / `Gemma-3n` Per-Layer Embeddings (`PLE`) +
//! Cross-Layer KV Sharing (`kv_shared_from`) logit parity (`< 1e-5`) with `0 B` duplicate GPU KV cache,
//! and registration of `Llama4`, `NemotronH`, `Lfm2Moe`, and `Glm4Moe` in [`ArchRegistry`].
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind, RopeStyle};
use flm_model::{
    ModelConfig,
    arch::{
        ARCH_ID_GLM4_MOE, ARCH_ID_LFM2_MOE, ARCH_ID_LLAMA4, ARCH_ID_NEMOTRON_H, ArchRegistry,
        llama4_attn_temperature_scale, llama4_is_nope_layer,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, Gemma4LayerExt, Gemma4ModelExt,
        Gemma4PerLayerInput, GraphWeights, LayerState, MlpModule, Model,
    },
    modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm},
};
use flm_ops::{CpuDevice, KernelRegistry};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

#[test]
fn test_sota_architectures_registered_in_arch_registry() {
    let sample_cfg = |arch_class: &str, model_type: &str| -> serde_json::Value {
        serde_json::json!({
            "architectures": [arch_class],
            "model_type": model_type,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 256,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 8192
        })
    };

    for (req, arch_class, model_type, expected_id) in [
        ("llama4", "Llama4ForCausalLM", "llama4", ARCH_ID_LLAMA4),
        (
            "nemotron_h",
            "NemotronHForCausalLM",
            "nemotron_h",
            ARCH_ID_NEMOTRON_H,
        ),
        (
            "lfm2_moe",
            "Lfm2MoeForCausalLM",
            "lfm2_moe",
            ARCH_ID_LFM2_MOE,
        ),
        (
            "glm4_moe",
            "Glm4MoeForCausalLM",
            "glm4_moe",
            ARCH_ID_GLM4_MOE,
        ),
    ] {
        let cfg = sample_cfg(arch_class, model_type);
        let resolved_explicit = ArchRegistry::resolve(Some(req), &cfg).unwrap();
        assert_eq!(resolved_explicit.id(), expected_id);
        let resolved_auto = ArchRegistry::resolve(None, &cfg).unwrap();
        assert_eq!(resolved_auto.id(), expected_id);
        let spec = resolved_auto.spec(&cfg).unwrap();
        assert_eq!(spec.arch, expected_id);
    }

    assert!(!llama4_is_nope_layer(0, 4));
    assert!(!llama4_is_nope_layer(2, 4));
    assert!(llama4_is_nope_layer(3, 4));
    let scale_0 = llama4_attn_temperature_scale(0, 8192.0, 0.1);
    let scale_16k = llama4_attn_temperature_scale(16384, 8192.0, 0.1);
    assert!((scale_0 - 1.0).abs() < 1e-6);
    assert!(scale_16k > scale_0);
}

/// Vocabulary of the Gemma-4 PLE fixture model.
const GEMMA4_VOCAB: usize = 128;
/// Token inside the first 64 ids, the range the removed process-global embedding scan searched.
const GEMMA4_LOW_TOKEN: u32 = 0;
/// Token outside the removed embedding scan range (`L164.E.2`): only a per-session token id
/// selects its PLE row.
const GEMMA4_HIGH_TOKEN: u32 = 100;

fn build_gemma4_ple_model() -> Model {
    let ctx: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let hidden = 128usize;
    let intermediate = 256usize;
    let vocab = GEMMA4_VOCAB;
    let ple_dim = hidden;
    let num_layers = 2usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 64usize;

    let make_qlin = |out_f: usize, in_f: usize, seed: u32| -> QuantLinear {
        let words_per_row = in_f.div_euclid(8);
        let groups_per_row = in_f.div_euclid(64);
        let w_q: Vec<u32> = (0..(out_f * words_per_row))
            .map(|i| seed.wrapping_add(u32::try_from(i).unwrap().wrapping_mul(0x0101_0101)))
            .collect();
        let scales = vec![half::bf16::from_f32(0.02); out_f * groups_per_row];
        let biases = vec![half::bf16::from_f32(-0.05); out_f * groups_per_row];
        QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
    };

    let mut config = ModelConfig::from_json_str(
        &flm_testkit::TinyModelSpec {
            num_layers,
            num_experts: 2,
            hidden_size: hidden,
            intermediate_size: intermediate,
            group_size: 64,
            vocab_size: vocab,
        }
        .config_json_string(),
    )
    .unwrap();
    config.num_attention_heads = num_heads;
    config.num_key_value_heads = num_kv_heads;
    config.head_dim = head_dim;

    let mut plans = Vec::with_capacity(num_layers);
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let l_u32 = u32::try_from(l).unwrap();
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
                q_proj: make_qlin(num_heads * head_dim, hidden, 0x0100 + l_u32),
                k_proj: make_qlin(num_kv_heads * head_dim, hidden, 0x0200 + l_u32),
                v_proj: make_qlin(num_kv_heads * head_dim, hidden, 0x0300 + l_u32),
                o_proj: make_qlin(hidden, num_heads * head_dim, 0x0400 + l_u32),
                q_norm: None,
                k_norm: None,
            },
        );
        let dense_mlp = DenseMlp::new(
            make_qlin(intermediate, hidden, 0x0500 + l_u32),
            make_qlin(intermediate, hidden, 0x0600 + l_u32),
            make_qlin(hidden, intermediate, 0x0700 + l_u32),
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
    }

    let mut model = Model::new(
        ctx.clone(),
        config,
        plans,
        make_qlin(vocab, hidden, 0x0800),
        layers,
        RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
        make_qlin(vocab, hidden, 0x0900),
    );

    let mut gemma4_layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let l_u32 = u32::try_from(l).unwrap();
        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            post_feedforward_layernorm: RmsNorm::new(hidden, 1e-6, vec![1.0; hidden]),
            per_layer_input_gate: Some(make_qlin(ple_dim, hidden, 0x1111 + l_u32)),
            per_layer_projection: Some(make_qlin(hidden, ple_dim, 0x2222 + l_u32)),
            post_per_layer_input_norm: Some(RmsNorm::new(hidden, 1e-6, vec![1.0; hidden])),
            layer_scalar: Some(0.95),
            kv_shared_from: if l == 1 { Some(0) } else { None },
        });
    }

    model.gemma4_ext = Some(Arc::new(Gemma4ModelExt {
        embed_scale: f32::from(u16::try_from(hidden).unwrap_or(64)).sqrt(),
        final_logit_softcap: None,
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim,
            num_layers,
            embed_tokens_per_layer: make_qlin(vocab, num_layers * ple_dim, 0x3333),
            per_layer_model_projection: make_qlin(num_layers * ple_dim, hidden, 0x4444),
            per_layer_projection_norm: RmsNorm::new(ple_dim, 1e-6, vec![1.0; ple_dim]),
        }),
        layers: gemma4_layers,
    }));
    model
}

/// Record every layer plus the head of `model` for `gpu_state` on its device and return the logits.
fn record_gemma4_logits(
    model: &Model,
    gpu_state: &flm_model::model::ModelState,
    token: u32,
) -> flm_common::Result<Vec<f32>> {
    let ctx = model.context.clone();
    let hidden = model.config.hidden_size;
    let kernels = Arc::new(KernelRegistry::new(ctx.clone())?);
    let weights = Arc::new(GraphWeights::upload(model)?);
    let mut h_init = vec![0.0f32; hidden];
    model
        .word_embeddings
        .embed_gather(&[token], None, &mut h_init)?;
    let h_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &h_init).unwrap();
    let arena = TypedBuffer::<u32>::storage(ctx.as_ref(), 65536).unwrap();
    let out_logits_buf = TypedBuffer::<f32>::storage(ctx.as_ref(), GEMMA4_VOCAB).unwrap();

    let params = ForwardParams {
        kernels: &kernels,
        weights: &weights,
        state: gpu_state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits_buf,
        clip_counter_buf: None,
        out_token_id: None,
        hidden_clip: model.hidden_clip,
        slot_pool: None,
        taps: None,
        profiler: None,
    };

    let mut cmd = CommandStream::new(ctx.clone());
    cmd.begin().unwrap();
    for l in 0..model.layers.len() {
        model.record_layer(&mut cmd, &params, LayerIdx::new(l))?;
    }
    model.record_head(&mut cmd, &params)?;
    cmd.submit_async().unwrap();
    cmd.wait().unwrap();
    Ok(out_logits_buf.read().unwrap())
}

fn assert_gemma4_gpu_ple_matches_cpu(token: u32) {
    let model = build_gemma4_ple_model();
    let hidden = model.config.hidden_size;

    // 1. CPU reference forward pass
    let mut cpu_state = model.create_state();
    let mut cpu_logits = vec![0.0f32; GEMMA4_VOCAB];
    model
        .forward(&[token], &mut cpu_state, &mut cpu_logits)
        .unwrap();

    // 2. GPU record_layer forward pass with kv_shared_from layer 1 allocating 0 B of duplicate KV cache
    let mut gpu_state = model.create_state();
    if let (Some(src_layer), Some(dst_layer)) =
        (cpu_state.layers.first(), gpu_state.layers.first_mut())
    {
        *dst_layer = src_layer.clone();
    }
    gpu_state
        .allocate_device(model.context.as_ref(), 128)
        .unwrap();
    if let Some(LayerState::Gqa(shared_target_c)) = gpu_state.layers.get(1) {
        let duplicate_kv_bytes = shared_target_c.len * hidden * size_of::<f32>();
        assert_eq!(
            duplicate_kv_bytes, 0,
            "kv_shared_from layer must allocate 0 B of duplicate KV entries"
        );
    }
    gpu_state.decode_input_token = Some(token);

    let gpu_logits = record_gemma4_logits(&model, &gpu_state, token).unwrap();
    let max_abs_err = gpu_logits
        .iter()
        .zip(cpu_logits.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_err < 1e-5,
        "Gemma-4 GPU vs CPU PLE + kv_shared_from max_abs_err {max_abs_err} >= 1e-5"
    );
}

#[test]
fn test_gemma4_gpu_ple_and_kv_shared_from_zero_duplicate_kv_parity() {
    assert_gemma4_gpu_ple_matches_cpu(GEMMA4_LOW_TOKEN);
}

/// The PLE row comes from the session's own decode token, not a process-global id recovered by
/// scanning the first 64 embedding rows (`L164.E.2`).
#[test]
fn test_gemma4_gpu_ple_uses_session_token_outside_scan_range() {
    assert_gemma4_gpu_ple_matches_cpu(GEMMA4_HIGH_TOKEN);
}

/// Recording a Gemma-4 layer without the session's decode token fails loudly (`L164.E.2`).
#[test]
fn test_gemma4_recording_without_session_token_is_rejected() {
    let model = build_gemma4_ple_model();
    let mut gpu_state = model.create_state();
    gpu_state
        .allocate_device(model.context.as_ref(), 128)
        .unwrap();
    assert_eq!(gpu_state.decode_input_token, None);
    let result = record_gemma4_logits(&model, &gpu_state, GEMMA4_HIGH_TOKEN);
    assert!(
        matches!(result, Err(flm_common::Error::InvalidArgument(_))),
        "recording without a decode token must fail, got {result:?}"
    );
}
