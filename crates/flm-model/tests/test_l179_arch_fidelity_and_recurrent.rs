// verification-level: V5
//! Integration and CPU/Vulkan GPU parity suite for `L179.C`:
//! 1. `stacked.rs` scoped-thread upload error propagation (zero silent zero-filled expert weights).
//! 2. Zero synthetic MTP fallbacks on missing tensors & strict head/expert/dim parsing in `arch/`,
//!    plus un-gated `Llama-4` periodic `NoPE` without `sliding_window`.
//! 3. Non-vacuous isolated `residual_multiplier`, isolated `attention_multiplier`, and full
//!    `Granite`, `Cohere-2`, & `MiniCPM` scaling CPU vs Vulkan GPU parity (`diff_vs_baseline > 0.2`).
//! 4. Non-vacuous `SmolLM3` & `Llama-4` `NoPE` (`GqaRopeMode::NoPositionalEncoding`) and
//!    `partial_rotary_factor = 0.5` vs `Rotary` position invariance, causal masking, and
//!    CPU vs Vulkan GPU parity (`diff_vs_rotary > 0.2` vs `tol <= 5e-3`).
//! 5. First-class `Mamba2SsdState` & `Rwkv7State` `DecoderLayer` / `Model` / `ModelExecutionSession`
//!    wiring with zero steady-state per-token scratch allocations and CPU vs Vulkan parity.
#![forbid(unsafe_code)]
#![cfg(test)]

mod l179_arch_fidelity_support;

use std::{collections::HashMap, sync::Arc};

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DType, Dims, Error,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, SoftmaxTopKSpec,
};
use flm_model::{
    ArchError, ArchRegistry, BailingConfig,
    arch::{Architecture, DeepSeekArch, Llama4Arch, extract_qwen_mtp_module},
    load_model_from_dir,
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ModelState,
    },
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaKvCache, GqaProjections},
        linear::{QuantBuffer, QuantLinear},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
        recurrent::RecurrentLayerState,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::{
    CountingAllocator, LlamaVariant, SmokeArchFamily, SmokeCheckpointSpec, SyntheticTensor,
    TinyLlamaSpec, TinyModelSpec, max_abs_diff, write_random_synthetic_checkpoint,
    write_synthetic_checkpoint,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};
use half::bf16;
use l179_arch_fidelity_support::*;
use serde_json::json;
use tempfile::TempDir;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn test_stacked_expert_upload_propagates_scoped_worker_errors() -> flm_common::Result<()> {
    let (_vk, dev, _registry) = init_vulkan_device()?;

    let valid_model = build_tiny_moe_model(Arc::clone(&dev))?;
    let uploaded = GraphWeights::upload(&valid_model)?;
    assert!(uploaded.device_bytes() > 0);

    let mut bad_wq_model = build_tiny_moe_model(Arc::clone(&dev))?;
    if let MlpModule::Moe(ref mut moe) = bad_wq_model.layers[0].mlp {
        let words_len = moe.experts[2].gate_proj.w_q.len();
        moe.experts[2].gate_proj.w_q = QuantBuffer::DeviceUploaded { len: words_len };
    }
    let wq_err = GraphWeights::upload(&bad_wq_model)
        .expect_err("DeviceUploaded expert w_q without host bytes must fail GraphWeights::upload");
    assert!(
        matches!(wq_err, Error::Tensor(_)),
        "expected Error::Tensor from scoped w_q upload worker, got {wq_err:?}"
    );

    let mut bad_scales_model = build_tiny_moe_model(Arc::clone(&dev))?;
    if let MlpModule::Moe(ref mut moe) = bad_scales_model.layers[0].mlp {
        let groups_len = moe.experts[3].up_proj.scales.len();
        moe.experts[3].up_proj.scales = QuantBuffer::DeviceUploaded { len: groups_len };
    }
    let scales_err = GraphWeights::upload(&bad_scales_model).expect_err(
        "DeviceUploaded expert scales without host bytes must fail GraphWeights::upload",
    );
    assert!(
        matches!(scales_err, Error::Tensor(_)),
        "expected Error::Tensor from scoped bf16 scale upload worker, got {scales_err:?}"
    );
    Ok(())
}

#[test]
fn test_mtp_no_synthetic_prng_strict_arch_parsing_and_llama4_nope() {
    let empty_tensors: HashMap<String, Vec<f32>> = HashMap::new();

    // 1. Qwen MTP: 0 -> Ok(None); >= 1 with missing tensors -> Err(MissingTensor); missing dims -> Err(Config).
    let qwen_no_mtp = json!({ "hidden_size": 64, "vocab_size": 256, "mtp_num_hidden_layers": 0 });
    assert!(
        extract_qwen_mtp_module(
            qwen_no_mtp.as_object().expect("json object"),
            &empty_tensors
        )
        .expect("mtp_num_hidden_layers == 0 should return Ok(None)")
        .is_none()
    );
    let qwen_mtp_missing =
        json!({ "hidden_size": 64, "vocab_size": 256, "mtp_num_hidden_layers": 1 });
    assert!(matches!(
        extract_qwen_mtp_module(
            qwen_mtp_missing.as_object().expect("json object"),
            &empty_tensors
        ),
        Err(Error::MissingTensor(_))
    ));
    let qwen_mtp_no_dims = json!({ "mtp_num_hidden_layers": 1 });
    assert!(matches!(
        extract_qwen_mtp_module(
            qwen_mtp_no_dims.as_object().expect("json object"),
            &empty_tensors
        ),
        Err(Error::Config(_))
    ));

    // 2. Bailing NextN MTP: 0 -> Ok(None); >= 1 with missing tensors -> Err(MissingTensor).
    let mut bailing_cfg =
        BailingConfig::from_json_str(&TinyModelSpec::default().config_json_string())
            .expect("parse TinyModelSpec BailingConfig");
    bailing_cfg.num_nextn_predict_layers = Some(0);
    assert!(
        bailing_cfg
            .build_mtp_module(&empty_tensors)
            .expect("0 nextn -> None")
            .is_none()
    );
    bailing_cfg.num_nextn_predict_layers = Some(1);
    assert!(matches!(
        bailing_cfg.build_mtp_module(&empty_tensors),
        Err(Error::MissingTensor(_))
    ));

    // 3. Strict dimension/head/expert validation across Granite, SmolLM3, Phimoe, Qwen, Llama, Mixtral, Gemma, BitNet, DeepSeek.
    let drop_key = |mut v: serde_json::Value, key: &str| {
        if let Some(m) = v.as_object_mut() {
            assert!(m.remove(key).is_some());
        }
        v
    };
    let granite_ok = base_4layer_cfg("GraniteForCausalLM", "granite", 10_000.0);
    let qwen3_ok = base_4layer_cfg("Qwen3ForCausalLM", "qwen3", 10_000.0);
    let qwen3_moe_ok = with_json_fields(
        base_4layer_cfg("Qwen3MoeForCausalLM", "qwen3_moe", 10_000.0),
        &[
            ("moe_intermediate_size", json!(64)),
            ("num_experts", json!(8)),
            ("num_experts_per_tok", json!(2)),
        ],
    );
    let invalid_configs = [
        (
            "granite_missing_heads",
            drop_key(granite_ok.clone(), "num_attention_heads"),
        ),
        (
            "granite_zero_logits_scaling",
            with_json_fields(granite_ok, &[("logits_scaling", json!(0.0))]),
        ),
        (
            "smollm3_missing_inter",
            drop_key(
                base_4layer_cfg("SmolLM3ForCausalLM", "smollm3", 10_000.0),
                "intermediate_size",
            ),
        ),
        (
            "phimoe_missing_experts",
            base_4layer_cfg("PhimoeForCausalLM", "phimoe", 10_000.0),
        ),
        (
            "qwen3_missing_heads",
            drop_key(qwen3_ok.clone(), "num_attention_heads"),
        ),
        (
            "qwen3_missing_inter",
            drop_key(qwen3_ok, "intermediate_size"),
        ),
        (
            "qwen3_moe_missing_experts",
            drop_key(qwen3_moe_ok.clone(), "num_experts"),
        ),
        (
            "qwen3_moe_missing_topk",
            drop_key(qwen3_moe_ok, "num_experts_per_tok"),
        ),
        (
            "llama_missing_heads",
            drop_key(
                base_4layer_cfg("LlamaForCausalLM", "llama", 10_000.0),
                "num_attention_heads",
            ),
        ),
        (
            "mixtral_missing_experts",
            with_json_fields(
                base_4layer_cfg("MixtralForCausalLM", "mixtral", 10_000.0),
                &[("num_experts_per_tok", json!(2))],
            ),
        ),
        (
            "gemma2_missing_heads",
            drop_key(
                base_4layer_cfg("Gemma2ForCausalLM", "gemma2", 10_000.0),
                "num_attention_heads",
            ),
        ),
        (
            "bitnet_missing_heads",
            drop_key(
                base_4layer_cfg("BitNetForCausalLM", "bitnet", 10_000.0),
                "num_attention_heads",
            ),
        ),
    ];
    for (label, bad_cfg) in invalid_configs {
        let adapter = ArchRegistry::resolve(None, &bad_cfg).expect("resolve family adapter");
        assert!(
            matches!(adapter.spec(&bad_cfg), Err(ArchError::ParseError { .. })),
            "{label}: malformed config must fail with ArchError::ParseError instead of guessing defaults"
        );
    }

    let deepseek_missing_mla = with_json_fields(
        base_4layer_cfg("DeepseekV3ForCausalLM", "deepseek_v3", 10_000.0),
        &[
            ("moe_intermediate_size", json!(64)),
            ("n_routed_experts", json!(8)),
            ("num_experts_per_tok", json!(2)),
        ],
    );
    assert!(matches!(
        DeepSeekArch.spec(&deepseek_missing_mla),
        Err(ArchError::ParseError { .. })
    ));

    // 4. Regression test: `Llama4Arch::spec` MUST enable periodic `NoPositionalEncoding` layers
    // even when `"sliding_window"` is completely absent from `config.json`.
    let llama4_no_swa = with_json_fields(
        base_4layer_cfg("Llama4ForCausalLM", "llama4", 10_000.0),
        &[("num_hidden_layers", json!(8))],
    );
    let llama4_adapter = ArchRegistry::resolve(None, &llama4_no_swa).expect("resolve Llama4");
    let llama4_spec = llama4_adapter
        .spec(&llama4_no_swa)
        .expect("parse Llama4 spec without sliding_window");
    assert_eq!(llama4_spec.attn_cfgs.len(), 2);
    for (idx, plan) in llama4_spec.layers.iter().enumerate() {
        let AttentionSpec::Gqa(ref g) = llama4_spec.attn_cfgs[plan.attn_cfg.get()] else {
            panic!("expected GQA spec on Llama4 layer {idx}");
        };
        let expected = if idx == 3 || idx == 7 {
            GqaRopeMode::NoPositionalEncoding
        } else {
            GqaRopeMode::Rotary
        };
        assert_eq!(g.rope_mode, expected, "Llama4 layer {idx} without SWA");
    }

    let llama4_interval2 = with_json_fields(
        base_4layer_cfg("Llama4ForCausalLM", "llama4", 10_000.0),
        &[("no_rope_layer_interval", json!(2))],
    );
    let l4_spec = Llama4Arch
        .spec(&llama4_interval2)
        .expect("Llama4Arch::spec with interval=2");
    assert_eq!(l4_spec.layers[0].attn_cfg, CfgIdx::new(0));
    assert_eq!(l4_spec.layers[1].attn_cfg, CfgIdx::new(1));
    assert_eq!(l4_spec.layers[2].attn_cfg, CfgIdx::new(0));
    assert_eq!(l4_spec.layers[3].attn_cfg, CfgIdx::new(1));

    // Explicit `no_rope_layers: [1, 0, 1, 0]` array without `sliding_window`.
    let llama4_arr = with_json_fields(
        base_4layer_cfg("Llama4ForCausalLM", "llama4", 10_000.0),
        &[("no_rope_layers", json!([1, 0, 1, 0]))],
    );
    let arr_spec = llama4_adapter.spec(&llama4_arr).expect("Llama4 array spec");
    for (idx, expected) in [
        GqaRopeMode::Rotary,
        GqaRopeMode::NoPositionalEncoding,
        GqaRopeMode::Rotary,
        GqaRopeMode::NoPositionalEncoding,
    ]
    .into_iter()
    .enumerate()
    {
        let AttentionSpec::Gqa(ref g) = arr_spec.attn_cfgs[arr_spec.layers[idx].attn_cfg.get()]
        else {
            panic!("expected GQA spec");
        };
        assert_eq!(g.rope_mode, expected);
    }
}

#[test]
fn test_isolated_residual_multiplier_and_family_scaling_vulkan_gpu_parity() -> flm_common::Result<()>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (_vk, dev, registry) = init_vulkan_device()?;

    let mut four_layer = TinyLlamaSpec::new(LlamaVariant::Llama);
    four_layer.num_layers = 4;
    four_layer.hidden_size = TEST_HIDDEN;
    four_layer.intermediate_size = TEST_INTER;
    four_layer.vocab_size = TEST_VOCAB;
    four_layer.quant = QuantScheme::Affine4Bit {
        group_size: TEST_GROUP_SIZE,
    };
    let tensors = four_layer.build_tensors();
    let prompt = [5_u32, 17, 39, 64, 112, 183];

    let make_granite_cfg =
        |embed_mult: f32, res_mult: f32, attn_mult: Option<f32>, logits_scaling: f32| {
            let mut obj = with_json_fields(
                base_4layer_cfg("GraniteForCausalLM", "granite", 10_000.0),
                &[
                    ("embedding_multiplier", json!(embed_mult)),
                    ("residual_multiplier", json!(res_mult)),
                    ("logits_scaling", json!(logits_scaling)),
                ],
            );
            if let (Some(am), Some(map)) = (attn_mult, obj.as_object_mut()) {
                map.insert("attention_multiplier".to_owned(), json!(am));
            }
            obj
        };

    // A. Unit baseline (`embedding_multiplier = 1.0`, `residual_multiplier = 1.0`, `logit_scale = 1.0`).
    let (_unit_dir, unit_model) = load_balanced_model(
        &dev,
        &make_granite_cfg(1.0, 1.0, None, 1.0),
        &tensors,
        HIGH_SIGNAL_SEED,
    )?;
    assert_eq!(unit_model.embedding_multiplier(), None);
    assert_eq!(unit_model.residual_multiplier(), None);
    assert_eq!(unit_model.logit_scale(), None);
    let (cpu_unit, gpu_unit) = run_cpu_and_gpu_forward(&dev, &registry, &unit_model, &prompt)?;
    assert!(
        max_abs_diff(&cpu_unit, &gpu_unit) < TOL_QUANT_GPU_PARITY,
        "unit Granite CPU vs GPU parity failed: {}",
        max_abs_diff(&cpu_unit, &gpu_unit)
    );

    // B. Isolated `residual_multiplier = 0.25` (with `embedding_multiplier = 1.0`, `logit_scale = 1.0`).
    // Disabling `GraphRecorder::record_residual_add` multiplier turns `gpu_res` into `gpu_unit`,
    // violating BOTH CPU-vs-GPU parity AND `gpu_res` vs `gpu_unit` by > 0.20 (>> 5e-3).
    let (_res_dir, res_model) = load_balanced_model(
        &dev,
        &make_granite_cfg(1.0, ISOLATED_RESIDUAL_MULT, None, 1.0),
        &tensors,
        HIGH_SIGNAL_SEED,
    )?;
    assert_eq!(res_model.embedding_multiplier(), None);
    assert_eq!(
        res_model.residual_multiplier(),
        Some(ISOLATED_RESIDUAL_MULT)
    );
    assert_eq!(res_model.logit_scale(), None);
    let (cpu_res, gpu_res) = run_cpu_and_gpu_forward(&dev, &registry, &res_model, &prompt)?;
    let res_parity_diff = max_abs_diff(&cpu_res, &gpu_res);
    let res_gpu_effect = max_abs_diff(&gpu_res, &gpu_unit);
    assert!(
        res_parity_diff < TOL_QUANT_GPU_PARITY,
        "isolated residual_multiplier=0.25 CPU vs GPU diverged: max_abs_diff={res_parity_diff}"
    );
    assert!(
        res_gpu_effect > MIN_NON_VACUOUS_LOGIT_DELTA,
        "isolated residual_multiplier=0.25 must shift GPU logits by > {MIN_NON_VACUOUS_LOGIT_DELTA}, got {res_gpu_effect}"
    );
    assert_eq!(greedy_argmax(&cpu_res), greedy_argmax(&gpu_res));

    // C. Isolated `attention_multiplier = 1.5` (`embedding = 1.0`, `residual = 1.0`, `logit_scale = 1.0`).
    let (_attn_dir, attn_model) = load_balanced_model(
        &dev,
        &make_granite_cfg(1.0, 1.0, Some(ISOLATED_ATTN_MULT), 1.0),
        &tensors,
        HIGH_SIGNAL_SEED,
    )?;
    assert_eq!(attn_model.attention_multiplier(), Some(ISOLATED_ATTN_MULT));
    let (cpu_attn, gpu_attn) = run_cpu_and_gpu_forward(&dev, &registry, &attn_model, &prompt)?;
    let attn_gpu_effect = max_abs_diff(&gpu_attn, &gpu_unit);
    assert!(max_abs_diff(&cpu_attn, &gpu_attn) < TOL_QUANT_GPU_PARITY);
    assert!(
        attn_gpu_effect > MIN_NON_VACUOUS_LOGIT_DELTA,
        "isolated attention_multiplier must shift GPU logits by > {MIN_NON_VACUOUS_LOGIT_DELTA}, got {attn_gpu_effect}"
    );

    // D. Combined Granite, Cohere-2, and MiniCPM family multipliers on identical balanced weights.
    let family_cases = [
        (
            "granite_combined",
            make_granite_cfg(12.0, 0.22, Some(0.031_25), 8.0),
            Some(12.0_f32),
            Some(0.22_f32),
            Some(0.125_f32),
        ),
        (
            "cohere2",
            with_json_fields(
                base_4layer_cfg("Cohere2ForCausalLM", "cohere2", 10_000.0),
                &[("logit_scale", json!(0.125))],
            ),
            None,
            None,
            Some(0.125_f32),
        ),
        (
            "minicpm",
            with_json_fields(
                base_4layer_cfg("MiniCPMForCausalLM", "minicpm", 10_000.0),
                &[
                    ("scale_emb", json!(12.0)),
                    ("scale_depth", json!(0.5)),
                    ("dim_model_base", json!(32)),
                ],
            ),
            Some(12.0_f32),
            Some(0.25_f32),
            Some(0.5_f32),
        ),
    ];

    for (label, cfg_json, exp_emb, exp_res, exp_lscale) in family_cases {
        let (_dir, model) = load_balanced_model(&dev, &cfg_json, &tensors, HIGH_SIGNAL_SEED)?;
        assert_eq!(
            model.embedding_multiplier().map(|v| (v * 1e4).round()),
            exp_emb.map(|v| (v * 1e4).round()),
            "{label}: embedding_multiplier mismatch"
        );
        assert_eq!(
            model.residual_multiplier().map(|v| (v * 1e4).round()),
            exp_res.map(|v| (v * 1e4).round()),
            "{label}: residual_multiplier mismatch"
        );
        assert_eq!(
            model.logit_scale().map(|v| (v * 1e4).round()),
            exp_lscale.map(|v| (v * 1e4).round()),
            "{label}: logit_scale mismatch"
        );

        let (cpu_logits, gpu_logits) = run_cpu_and_gpu_forward(&dev, &registry, &model, &prompt)?;
        assert!(
            max_abs_diff(&gpu_logits, &gpu_unit) > MIN_NON_VACUOUS_LOGIT_DELTA,
            "{label}: GPU logits did not diverge materially from unit baseline"
        );
        let mut batch_state = model.create_state();
        let mut batch_logits = vec![0.0_f32; prompt.len() * TEST_VOCAB];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            model.forward_batch_all_logits(&prompt, &mut batch_state, &mut batch_logits)
        })?;
        assert!(
            max_abs_diff(
                &cpu_logits,
                &batch_logits[(prompt.len() - 1) * TEST_VOCAB..]
            ) < TOL_EXACT_F32
        );
        let gpu_diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(
            gpu_diff < TOL_QUANT_GPU_PARITY,
            "{label}: CPU vs Vulkan GPU parity failed: max_abs_diff={gpu_diff}"
        );
        assert_eq!(greedy_argmax(&cpu_logits), greedy_argmax(&gpu_logits));
    }

    Ok(())
}

#[test]
fn test_nope_llama4_and_partial_rotary_non_vacuous_vulkan_gpu_parity() -> flm_common::Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (_vk, dev, registry) = init_vulkan_device()?;

    // 1. Direct GqaAttention position-invariance proof on CPU.
    let make_gqa = |rope_mode: GqaRopeMode| {
        GqaAttention::new(
            GqaConfig {
                num_heads: TEST_HEADS,
                num_kv_heads: TEST_KV_HEADS,
                head_dim: TEST_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 10_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 301),
                k_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 302),
                v_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 303),
                o_proj: make_deterministic_quant_linear(TEST_HIDDEN, TEST_HIDDEN, 304),
                q_norm: None,
                k_norm: None,
            },
        )
        .with_rope_mode(rope_mode)
    };
    let nope_gqa = make_gqa(GqaRopeMode::NoPositionalEncoding);
    let rotary_gqa = make_gqa(GqaRopeMode::Rotary);
    assert_eq!(nope_gqa.rotary_dim(), 0);
    assert_eq!(nope_gqa.inv_freqs().len(), 0);
    assert_eq!(rotary_gqa.rotary_dim(), TEST_HEAD_DIM);

    let hidden_u16 = u16::try_from(TEST_HIDDEN).expect("hidden fits u16");
    let x_ctx: Vec<f32> = (0..hidden_u16)
        .map(|i| (f32::from(i) * 0.29 + 0.4).cos())
        .collect();
    let x_probe: Vec<f32> = (0..hidden_u16)
        .map(|i| (f32::from(i) * 0.13).sin())
        .collect();
    let mut sink = vec![0.0_f32; TEST_HIDDEN];
    let (mut out_a, mut out_b) = (vec![0.0_f32; TEST_HIDDEN], vec![0.0_f32; TEST_HIDDEN]);
    let (mut nc1, mut nc2) = (
        GqaKvCache::new(TEST_KV_HEADS, TEST_HEAD_DIM),
        GqaKvCache::new(TEST_KV_HEADS, TEST_HEAD_DIM),
    );
    nope_gqa.forward(&x_ctx, 0, &mut nc1, &mut sink);
    nope_gqa.forward(&x_ctx, 0, &mut nc2, &mut sink);
    nope_gqa.forward(&x_probe, 1, &mut nc1, &mut out_a);
    nope_gqa.forward(&x_probe, 37, &mut nc2, &mut out_b);
    assert_eq!(
        out_a, out_b,
        "NoPE output must be invariant across positions"
    );

    // 2. End-to-end 4-layer high-signal checkpoints over 12 positions (`rope_theta = 16.0`):
    // comparing full Rotary, SmolLM3 periodic NoPE, SmolLM3 all-NoPE, Llama-4 NoPE (without SWA),
    // and partial_rotary_factor = 0.5 on identical weights.
    let mut builder = TinyLlamaSpec::new(LlamaVariant::Llama);
    builder.num_layers = 4;
    builder.hidden_size = TEST_HIDDEN;
    builder.intermediate_size = TEST_INTER;
    builder.vocab_size = TEST_VOCAB;
    builder.quant = QuantScheme::Affine4Bit {
        group_size: TEST_GROUP_SIZE,
    };
    let tensors = builder.build_tensors();

    let smol_base = || base_4layer_cfg("SmolLM3ForCausalLM", "smollm3", FAST_NOPE_CONTRAST_THETA);
    let rotary_cfg = with_json_fields(smol_base(), &[("no_rope_layer_interval", json!(0))]);
    let smol_periodic_cfg = with_json_fields(smol_base(), &[("no_rope_layer_interval", json!(2))]);
    let smol_all_nope_cfg = with_json_fields(smol_base(), &[("no_rope_layer_interval", json!(1))]);
    let llama4_no_swa_cfg = with_json_fields(
        base_4layer_cfg("Llama4ForCausalLM", "llama4", FAST_NOPE_CONTRAST_THETA),
        &[("no_rope_layer_interval", json!(2))],
    );
    let mut partial_rotary_cfg =
        base_4layer_cfg("Qwen2ForCausalLM", "qwen2", FAST_NOPE_CONTRAST_THETA);
    if let Some(map) = partial_rotary_cfg.as_object_mut() {
        assert!(map.remove("rope_theta").is_some());
        map.insert(
            "rope_parameters".to_owned(),
            json!({
                "rope_type": "default",
                "rope_theta": FAST_NOPE_CONTRAST_THETA,
                "partial_rotary_factor": PARTIAL_ROTARY_HALF
            }),
        );
    }

    let (_rot_d, rot_model) = load_balanced_model(&dev, &rotary_cfg, &tensors, HIGH_SIGNAL_SEED)?;
    let (_per_d, per_model) =
        load_balanced_model(&dev, &smol_periodic_cfg, &tensors, HIGH_SIGNAL_SEED)?;
    let (_all_d, all_nope_model) =
        load_balanced_model(&dev, &smol_all_nope_cfg, &tensors, HIGH_SIGNAL_SEED)?;
    let (_l4_d, l4_model) =
        load_balanced_model(&dev, &llama4_no_swa_cfg, &tensors, HIGH_SIGNAL_SEED)?;
    let (_half_d, half_model) =
        load_balanced_model(&dev, &partial_rotary_cfg, &tensors, HIGH_SIGNAL_SEED)?;

    for idx in [0usize, 1, 2, 3] {
        let expected = if idx % 2 == 1 {
            GqaRopeMode::NoPositionalEncoding
        } else {
            GqaRopeMode::Rotary
        };
        let AttentionModule::Gqa(ref sg) = per_model.layers[idx].attention else {
            panic!("expected GQA");
        };
        let AttentionModule::Gqa(ref lg) = l4_model.layers[idx].attention else {
            panic!("expected GQA");
        };
        assert_eq!(sg.rope_mode, expected);
        assert_eq!(lg.rope_mode, expected);
    }

    // Causal masking check on periodic NoPE model.
    let seq_a = [4_u32, 9, 15, 22];
    let seq_b = [4_u32, 9, 15, 199];
    let mut logits_a = vec![0.0_f32; seq_a.len() * TEST_VOCAB];
    let mut logits_b = vec![0.0_f32; seq_b.len() * TEST_VOCAB];
    per_model.forward_batch_all_logits(&seq_a, &mut per_model.create_state(), &mut logits_a)?;
    per_model.forward_batch_all_logits(&seq_b, &mut per_model.create_state(), &mut logits_b)?;
    assert!(max_abs_diff(&logits_a[..3 * TEST_VOCAB], &logits_b[..3 * TEST_VOCAB]) < TOL_EXACT_F32);
    assert!(max_abs_diff(&logits_a[3 * TEST_VOCAB..], &logits_b[3 * TEST_VOCAB..]) > 0.1);

    let (cpu_rot, gpu_rot) =
        run_cpu_and_gpu_forward(&dev, &registry, &rot_model, &MULTI_POS_PROMPT)?;
    let (cpu_per, gpu_per) =
        run_cpu_and_gpu_forward(&dev, &registry, &per_model, &MULTI_POS_PROMPT)?;
    let (cpu_all, gpu_all) =
        run_cpu_and_gpu_forward(&dev, &registry, &all_nope_model, &MULTI_POS_PROMPT)?;
    let (cpu_l4, gpu_l4) = run_cpu_and_gpu_forward(&dev, &registry, &l4_model, &MULTI_POS_PROMPT)?;
    let (cpu_half, gpu_half) =
        run_cpu_and_gpu_forward(&dev, &registry, &half_model, &MULTI_POS_PROMPT)?;

    for (name, cpu_l, gpu_l) in [
        ("rotary", &cpu_rot, &gpu_rot),
        ("smollm3_periodic_nope", &cpu_per, &gpu_per),
        ("smollm3_all_nope", &cpu_all, &gpu_all),
        ("llama4_nope_no_swa", &cpu_l4, &gpu_l4),
        ("partial_rotary_half", &cpu_half, &gpu_half),
    ] {
        let diff = max_abs_diff(cpu_l, gpu_l);
        assert!(
            diff < TOL_QUANT_GPU_PARITY,
            "{name}: CPU vs Vulkan GPU parity failed: max_abs_diff={diff}"
        );
        assert_eq!(greedy_argmax(cpu_l), greedy_argmax(gpu_l), "{name}: argmax");
    }

    // Non-vacuous GPU separation: disabling NoPE OR forcing rotary_dim = head_dim / 0 fails by > 0.20!
    for (label, a, b) in [
        ("smollm3_periodic_nope vs rotary", &gpu_per, &gpu_rot),
        ("smollm3_all_nope vs rotary", &gpu_all, &gpu_rot),
        ("llama4_nope_no_swa vs rotary", &gpu_l4, &gpu_rot),
        ("partial_rotary_half vs full_rotary", &gpu_half, &gpu_rot),
        ("partial_rotary_half vs all_nope", &gpu_half, &gpu_all),
    ] {
        let delta = max_abs_diff(a, b);
        assert!(
            delta > MIN_NON_VACUOUS_LOGIT_DELTA,
            "{label}: GPU logits must differ by > {MIN_NON_VACUOUS_LOGIT_DELTA}, got {delta}"
        );
    }

    Ok(())
}

#[test]
fn test_mamba2_and_rwkv7_first_class_layers_and_vulkan_gpu_parity() -> flm_common::Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (_vk, dev, registry) = init_vulkan_device()?;

    let mamba2_cfg = json!({
        "architectures": ["Mamba2ForCausalLM"], "model_type": "mamba2",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_hidden_layers": 2,
        "vocab_size": TEST_VOCAB, "d_state": 16, "conv_kernel": 4
    });
    let mamba2_spec = ArchRegistry::resolve(None, &mamba2_cfg)
        .expect("resolve Mamba2")
        .spec(&mamba2_cfg)
        .expect("spec Mamba2");
    assert_eq!(mamba2_spec.layers[0].attention, AttentionKind::Mamba2);

    let rwkv7_cfg = json!({
        "architectures": ["Rwkv7ForCausalLM"], "model_type": "rwkv7",
        "hidden_size": TEST_HIDDEN, "intermediate_size": TEST_INTER,
        "num_attention_heads": TEST_HEADS, "num_hidden_layers": 2,
        "vocab_size": TEST_VOCAB
    });
    let rwkv7_spec = ArchRegistry::resolve(None, &rwkv7_cfg)
        .expect("resolve Rwkv7")
        .spec(&rwkv7_cfg)
        .expect("spec Rwkv7");
    assert_eq!(rwkv7_spec.layers[0].attention, AttentionKind::Rwkv7);

    let tokens = [2_u32, 7, 13, 29];
    let followup = [41_u32];

    for (family, missing_tensor_substr) in [
        (SmokeArchFamily::Mamba2, "in_proj"),
        (SmokeArchFamily::Rwkv, "time_decay"),
    ] {
        let smoke = SmokeCheckpointSpec::new(family).with_seed(DEFAULT_SEED);

        // Missing recurrent tensor must fail loudly with `Error::MissingTensor`.
        let broken_dir = TempDir::new().expect("tempdir");
        let mut incomplete = smoke.build_tensors();
        incomplete.retain(|t| !t.name.contains(missing_tensor_substr));
        write_random_synthetic_checkpoint(
            broken_dir.path(),
            &smoke.config_json_string(),
            &incomplete,
            DEFAULT_SEED,
        )
        .expect("write incomplete checkpoint");
        assert!(matches!(
            load_model_from_dir(Arc::clone(&dev), broken_dir.path()),
            Err(Error::MissingTensor(_))
        ));

        // Valid checkpoint loads into first-class `AttentionModule::{Mamba2, Rwkv7}` and `LayerState::{Mamba2, Rwkv7}`.
        let valid_dir = TempDir::new().expect("create valid recurrent tempdir");
        let f32_smoke_tensors: Vec<SyntheticTensor> = smoke
            .build_tensors()
            .into_iter()
            .map(|mut t| {
                t.dtype = DType::F32;
                t
            })
            .collect();
        write_high_contrast_f32_checkpoint(
            valid_dir.path(),
            &smoke.config_json_string(),
            &f32_smoke_tensors,
            DEFAULT_SEED,
        );
        let model = load_model_from_dir(Arc::clone(&dev), valid_dir.path())?;
        assert!(model.has_recurrent_ssm_layers());
        assert!(matches!(GraphWeights::upload(&model), Err(_err)));

        // 1. CPU `Model::forward` vs GPU-allocated `Model::forward_batch` (routes to `forward_recurrent_gpu`)
        //    AND `ModelExecutionSession::forward` (also routes to `forward_recurrent_gpu`).
        let mut cpu_state = model.create_state();
        let mut gpu_state = model.create_state();
        gpu_state.allocate_device(dev.as_ref(), tokens.len() + 8)?;
        let mut cpu_logits = vec![0.0_f32; model.config.vocab_size];
        let mut gpu_logits = vec![0.0_f32; model.config.vocab_size];

        model.forward(&tokens, &mut cpu_state, &mut cpu_logits)?;
        model.forward_batch(&tokens, &mut gpu_state, Some(&mut gpu_logits))?;
        assert!(gpu_state.has_device_allocation());
        assert!(max_abs_diff(&cpu_logits, &gpu_logits) < TOL_RECURRENT_GPU_PARITY);
        assert_eq!(greedy_argmax(&cpu_logits), greedy_argmax(&gpu_logits));

        // 2. Verify preallocated scratch buffer capacities never reallocate on single-token steps.
        let cpu_caps_before = scratch_capacities(&cpu_state);
        let gpu_caps_before = scratch_capacities(&gpu_state);
        model.forward(&followup, &mut cpu_state, &mut cpu_logits)?;
        model.forward_recurrent_gpu(&registry, &followup, &mut gpu_state, &mut gpu_logits)?;
        assert_eq!(scratch_capacities(&cpu_state), cpu_caps_before);
        assert_eq!(scratch_capacities(&gpu_state), gpu_caps_before);
        assert!(max_abs_diff(&cpu_logits, &gpu_logits) < TOL_RECURRENT_GPU_PARITY);

        // 3. `ModelExecutionSession::forward` routes recurrent Class D models to Vulkan GPU automatically.
        let session_shape = SessionShape {
            max_context_tokens: 64,
            batch_size: 1,
            active_sessions: 1,
            expected_query_count: 1,
        };
        let plan = model.derive_execution_plan(&session_shape)?;
        let mut session = model.create_execution_session(plan)?;
        let mut session_logits = vec![0.0_f32; model.config.vocab_size];
        session.forward(&model, &tokens, &mut session_logits)?;
        session.forward(&model, &followup, &mut session_logits)?;
        assert!(session.state.has_device_allocation());
        assert!(max_abs_diff(&cpu_logits, &session_logits) < TOL_RECURRENT_GPU_PARITY);

        match (&cpu_state.layers[0], &gpu_state.layers[0]) {
            (LayerState::Mamba2(c), LayerState::Mamba2(g)) => {
                assert!(c.state_bytes() > 0 && g.has_device_allocation());
            }
            (LayerState::Rwkv7(c), LayerState::Rwkv7(g)) => {
                assert!(c.state_bytes() > 0 && g.has_device_allocation());
            }
            other => panic!("unexpected LayerState pair for {family:?}: {other:?}"),
        }

        let diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(
            diff < TOL_RECURRENT_GPU_PARITY,
            "{family:?}: CPU vs physical Vulkan step_token_gpu parity failed: max_abs_diff={diff}"
        );
        assert_eq!(greedy_argmax(&cpu_logits), greedy_argmax(&gpu_logits));

        // Gate 6: Prove 0 heap allocations during steady-state `Model::step_token` across Mamba2 & Rwkv7 decode steps.
        let mut step_state = model.create_state();
        let mut step_logits = vec![0.0_f32; model.config.vocab_size];
        model.step_token(tokens[0], &mut step_state, Some(&mut step_logits))?;
        model.step_token(tokens[1], &mut step_state, Some(&mut step_logits))?;
        CountingAllocator::reset_and_enable_tracking();
        for &tok in &[tokens[2], tokens[3], 5_u32, 11, 17, 23] {
            model.step_token(tok, &mut step_state, Some(&mut step_logits))?;
        }
        let allocs = CountingAllocator::disable_and_take_allocs();
        assert_eq!(
            allocs, 0,
            "{family:?}: steady-state Model::step_token allocated {allocs} heap blocks (expected 0)"
        );
    }

    Ok(())
}

#[test]
fn test_isolated_residual_multiplier_f32_gpu_parity_and_sensitivity() -> flm_common::Result<()> {
    let (_vk, dev, registry) = init_vulkan_device()?;

    let mut f32_builder = TinyLlamaSpec::new(LlamaVariant::Llama);
    f32_builder.num_layers = 4;
    f32_builder.hidden_size = TEST_HIDDEN;
    f32_builder.intermediate_size = TEST_INTER;
    f32_builder.vocab_size = TEST_VOCAB;
    f32_builder.quant = QuantScheme::Plain { dtype: DType::F32 };
    let f32_tensors: Vec<SyntheticTensor> = f32_builder
        .build_tensors()
        .into_iter()
        .map(|mut t| {
            t.dtype = DType::F32;
            t
        })
        .collect();

    // 1. Isolated `residual_multiplier = 0.25` (`embedding_multiplier = 1.0`, `logit_scale = 1.0`).
    let make_granite_res_cfg = |res_mult: f32| {
        json!({
            "architectures": ["GraniteForCausalLM"],
            "model_type": "granite",
            "hidden_size": TEST_HIDDEN,
            "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS,
            "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM,
            "num_hidden_layers": 4,
            "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10_000.0,
            "tie_word_embeddings": false,
            "embedding_multiplier": 1.0,
            "residual_multiplier": res_mult,
            "logits_scaling": 1.0
        })
    };
    let dir_res_025 = TempDir::new().expect("tempdir res 0.25");
    let dir_res_100 = TempDir::new().expect("tempdir res 1.0");
    write_high_contrast_f32_checkpoint(
        dir_res_025.path(),
        &make_granite_res_cfg(0.25).to_string(),
        &f32_tensors,
        DEFAULT_SEED,
    );
    write_high_contrast_f32_checkpoint(
        dir_res_100.path(),
        &make_granite_res_cfg(1.0).to_string(),
        &f32_tensors,
        DEFAULT_SEED,
    );
    let model_res_025 = load_model_from_dir(Arc::clone(&dev), dir_res_025.path())?;
    let model_res_100 = load_model_from_dir(Arc::clone(&dev), dir_res_100.path())?;
    assert_eq!(model_res_025.embedding_multiplier(), None);
    assert_eq!(model_res_025.logit_scale(), None);
    assert_eq!(model_res_025.residual_multiplier(), Some(0.25));

    let res_prompt = [3_u32, 11, 19, 27, 35, 43];
    let mut cpu_res_025 = vec![0.0_f32; TEST_VOCAB];
    let mut cpu_res_100 = vec![0.0_f32; TEST_VOCAB];
    flm_quant::q8_act::with_exact_f32_activations(|| -> flm_common::Result<()> {
        model_res_025.forward(
            &res_prompt,
            &mut model_res_025.create_state(),
            &mut cpu_res_025,
        )?;
        model_res_100.forward(
            &res_prompt,
            &mut model_res_100.create_state(),
            &mut cpu_res_100,
        )
    })?;
    let gpu_res_025 =
        run_gpu_record_forward_sequence(&dev, &registry, &model_res_025, &res_prompt)?;

    let res_gpu_diff = max_abs_diff(&cpu_res_025, &gpu_res_025);
    let res_sensitivity = max_abs_diff(&cpu_res_025, &cpu_res_100);
    assert!(
        res_gpu_diff < TOL_F32_GPU_PARITY,
        "isolated residual_multiplier=0.25 Vulkan GPU vs CPU parity failed: max_abs_diff={res_gpu_diff}"
    );
    assert!(
        res_sensitivity > MIN_ISOLATED_SENSITIVITY_DELTA,
        "isolated residual_multiplier=0.25 vs 1.0 sensitivity too small: {res_sensitivity}"
    );
    Ok(())
}

#[test]
fn test_isolated_nope_multi_token_f32_gpu_parity_and_sensitivity() -> flm_common::Result<()> {
    let (_vk, dev, registry) = init_vulkan_device()?;

    let mut f32_builder = TinyLlamaSpec::new(LlamaVariant::Llama);
    f32_builder.num_layers = 4;
    f32_builder.hidden_size = TEST_HIDDEN;
    f32_builder.intermediate_size = TEST_INTER;
    f32_builder.vocab_size = TEST_VOCAB;
    f32_builder.quant = QuantScheme::Plain { dtype: DType::F32 };
    let f32_tensors: Vec<SyntheticTensor> = f32_builder
        .build_tensors()
        .into_iter()
        .map(|mut t| {
            t.dtype = DType::F32;
            t
        })
        .collect();

    let make_smol_cfg = |nope_interval: usize| {
        json!({
            "architectures": ["SmolLM3ForCausalLM"],
            "model_type": "smollm3",
            "hidden_size": TEST_HIDDEN,
            "intermediate_size": TEST_INTER,
            "num_attention_heads": TEST_HEADS,
            "num_key_value_heads": TEST_KV_HEADS,
            "head_dim": TEST_HEAD_DIM,
            "num_hidden_layers": 4,
            "vocab_size": TEST_VOCAB,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500.0,
            "no_rope_layer_interval": nope_interval,
            "tie_word_embeddings": false
        })
    };
    let dir_nope = TempDir::new().expect("tempdir nope");
    let dir_rotary = TempDir::new().expect("tempdir all rotary");
    write_high_contrast_f32_checkpoint(
        dir_nope.path(),
        &make_smol_cfg(2).to_string(),
        &f32_tensors,
        DEFAULT_SEED ^ 0xA5A5,
    );
    write_high_contrast_f32_checkpoint(
        dir_rotary.path(),
        &make_smol_cfg(0).to_string(),
        &f32_tensors,
        DEFAULT_SEED ^ 0xA5A5,
    );
    let model_nope = load_model_from_dir(Arc::clone(&dev), dir_nope.path())?;
    let model_rotary = load_model_from_dir(Arc::clone(&dev), dir_rotary.path())?;
    let long_seq: [u32; 20] = [
        3, 7, 11, 16, 22, 29, 35, 41, 48, 53, 61, 68, 74, 83, 91, 99, 108, 117, 126, 139,
    ];
    let mut cpu_nope = vec![0.0_f32; TEST_VOCAB];
    let mut cpu_rotary = vec![0.0_f32; TEST_VOCAB];
    flm_quant::q8_act::with_exact_f32_activations(|| -> flm_common::Result<()> {
        model_nope.forward(&long_seq, &mut model_nope.create_state(), &mut cpu_nope)?;
        model_rotary.forward(&long_seq, &mut model_rotary.create_state(), &mut cpu_rotary)
    })?;
    let gpu_nope = run_gpu_record_forward_sequence(&dev, &registry, &model_nope, &long_seq)?;

    let nope_gpu_diff = max_abs_diff(&cpu_nope, &gpu_nope);
    let nope_sensitivity = max_abs_diff(&cpu_nope, &cpu_rotary);
    assert!(
        nope_gpu_diff < TOL_F32_GPU_PARITY,
        "isolated NoPE (seq_len=20) Vulkan GPU vs CPU parity failed: max_abs_diff={nope_gpu_diff}"
    );
    assert!(
        nope_sensitivity > MIN_ISOLATED_SENSITIVITY_DELTA,
        "isolated NoPE vs all-Rotary sensitivity too small: {nope_sensitivity}"
    );

    Ok(())
}
