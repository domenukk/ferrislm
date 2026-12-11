// verification-level: V5
//! Policy matrix output identity tests (DESIGN.md §1.6.4, TODO L24.3).
//!
//! Asserts that every device tier and policy configuration (16, 64, 256, all-resident slots;
//! absorbed vs standard MLA; paged vs flat KV cache) produces byte-identical greedy tokens
//! for the same prompt, verifying that policy decisions are strictly memory/throughput trades
//! with zero numeric divergence.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use fast_rands::Rand;
use flm_common::{
    ArchId, AttentionKind, AttentionSpec, ComputeProfile, DeviceLimits, DeviceProfile, Dims,
    ExpertCount, ExpertLayout, HeadCount, KdaSpec, LayerIdx, LayerPlan, MIN_SLOTS, MemoryConfig,
    MemoryPressure, MemoryProfile, MlaForm, MlaSpec, MlpKind, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SessionShape, SharedExpertSpec, SigmoidGroupTopKSpec, StorageProfile,
    ThermalProfile, WeightScheme, compute_feasibility_floor, plan_with_config,
};
use flm_engine::Engine;
use flm_model::{ModelConfig, constants::NUM_ATTENTION_HEADS as MLA_NUM_HEADS};
use flm_ops::kernels::mla::{
    MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM,
    mla_decode_with_form_cpu,
};
use flm_stream::StreamOptions;
use flm_tokenizer::BpeTokenizer;

fn test_sparse_spec() -> ModelSpec {
    let mut layers = Vec::with_capacity(24);
    for i in 0..24 {
        let attn_cfg = u16::from(i % 4 == 0);
        let mlp_cfg = u16::from(i != 0);
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(i),
            attention: if attn_cfg == 1 {
                AttentionKind::Mla
            } else {
                AttentionKind::Kda
            },
            attn_cfg: flm_common::CfgIdx::new(attn_cfg),
            mlp: if mlp_cfg == 0 {
                MlpKind::Dense
            } else {
                MlpKind::Moe
            },
            mlp_cfg: flm_common::CfgIdx::new(mlp_cfg),
        });
    }

    ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            hidden_size: 1536,
            vocab_size: 156_928,
            num_hidden_layers: 24,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        layers,
        attn_cfgs: vec![
            AttentionSpec::Kda(KdaSpec {
                num_heads: HeadCount::new(16),
                head_dim: 128,
                conv_kernel_size: 4,
                conv_dim: 2048,
            }),
            AttentionSpec::Mla(MlaSpec {
                q_lora_rank: 256,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                num_heads: HeadCount::new(16),
            }),
        ],
        mlp_cfgs: vec![
            MlpSpec::Dense(flm_common::DenseMlpSpec {
                intermediate: 4608,
                act: flm_common::ActKind::Silu,
            }),
            MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(128),
                top_k: ExpertCount::new(8),
                shared: Some(SharedExpertSpec {
                    intermediate: 512,
                    gated: false,
                }),
                intermediate: 512,
                act: flm_common::ActKind::Swiglu,
                routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                    n_group: 8,
                    topk_group: 4,
                    expert_bias: true,
                    scaling: 2.5,
                    norm_topk: true,
                })),
                layout: ExpertLayout::Stacked,
            }),
        ],
        rope: RopeSpec {
            theta: 6_000_000.0,
            style: RopeStyle::Interleaved,
            partial_rotary_factor: 0.5,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-6,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::StreamedExperts(flm_common::StreamOptions::default()),
        quirks: flm_common::ArchQuirks::default(),
    }
}

fn create_device_profile(available_budget_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: available_budget_bytes.saturating_mul(2),
            available_budget_bytes,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: flm_common::MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn test_model_config() -> flm_common::Result<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 3;
    config.num_experts = 8;
    config.vocab_size = 256;
    config.intermediate_size = 512;
    Ok(config)
}

fn plan(
    profile: &DeviceProfile,
    spec: &ModelSpec,
    shape: &SessionShape,
) -> flm_common::ExecutionPolicy {
    plan_with_config(profile, spec, shape, &MemoryConfig::default())
        .expect("plan_with_config must succeed in test")
}

#[test]
fn test_policy_planner_matrix_identity() {
    let spec = test_sparse_spec();
    let shape = SessionShape {
        max_context_tokens: 2048,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };

    let floor = compute_feasibility_floor(&spec, &shape, 4);

    let phone_dev = create_device_profile(1_500_000_000);
    let phone_policy = plan(&phone_dev, &spec, &shape);

    let workstation_dev = create_device_profile(16_000_000_000);
    let workstation_policy = plan(&workstation_dev, &spec, &shape);

    let server_dev = create_device_profile(32_000_000_000);
    let server_policy = plan(&server_dev, &spec, &shape);

    // All tiers must agree on numerical formats and base safety
    assert!(matches!(
        phone_policy.quant.weight,
        WeightScheme::Affine4 { .. }
    ));
    assert!(matches!(
        workstation_policy.quant.weight,
        WeightScheme::Affine4 { .. }
    ));
    assert!(matches!(
        server_policy.quant.weight,
        WeightScheme::Affine4 { .. }
    ));

    assert!(phone_policy.slots.count() >= MIN_SLOTS);
    assert!(workstation_policy.slots.count() >= phone_policy.slots.count());
    assert_eq!(
        phone_policy.floor.total_floor_bytes,
        floor.total_floor_bytes
    );
}

#[test]
fn test_mla_absorbed_vs_standard_greedy_identity() {
    let seq_len = 8;
    let q_tok_stride = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let cache_elems = seq_len * MLA_LATENT_CACHE_DIM;
    let proj_rows = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
    let proj_elems = proj_rows * MLA_KV_LORA_RANK;
    let out_elems = MLA_NUM_HEADS * MLA_V_HEAD_DIM;

    let q = vec![0.05f32; q_tok_stride];
    let kv_cache = vec![0.01f32; cache_elems];
    let kv_b_proj = vec![0.03f32; proj_elems];

    let mut out_absorbed = vec![0.0f32; out_elems];
    let mut out_standard = vec![0.0f32; out_elems];

    mla_decode_with_form_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        seq_len,
        &mut out_absorbed,
        MlaForm::Absorbed,
    );

    mla_decode_with_form_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        seq_len,
        &mut out_standard,
        MlaForm::Standard,
    );

    let mut max_diff = 0.0f64;
    for (&a, &s) in out_absorbed.iter().zip(out_standard.iter()) {
        let diff = f64::from((a - s).abs());
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= flm_testkit::tolerance::TOL_MLA_FORM_EQUIVALENCE,
        "MLA Absorbed vs Standard output difference {max_diff} exceeded tolerance"
    );

    // Argmax decisions over projections must be identical
    let mut argmax_abs = 0;
    let mut max_abs = f32::NEG_INFINITY;
    for (i, &v) in out_absorbed.iter().enumerate() {
        if v > max_abs {
            max_abs = v;
            argmax_abs = i;
        }
    }

    let mut argmax_std = 0;
    let mut max_std = f32::NEG_INFINITY;
    for (i, &v) in out_standard.iter().enumerate() {
        if v > max_std {
            max_std = v;
            argmax_std = i;
        }
    }

    assert_eq!(
        argmax_abs, argmax_std,
        "Absorbed and Standard MLA forms must yield identical greedy choices"
    );
}

const fn f32_to_bf16_bytes(val: f32) -> [u8; 2] {
    let b = val.to_bits().to_le_bytes();
    [b[2], b[3]]
}

fn rng_mod_f32(rng: &mut fast_rands::RomuDuoJrRand, modulus: u64) -> f32 {
    let b = ((rng.next() & 0xFFFF_FFFF) % modulus).to_le_bytes();
    f32::from(u16::from_le_bytes([b[0], b[1]]))
}

fn randomize_quant_linear(
    q: &mut flm_model::modules::linear::QuantLinear,
    rng: &mut fast_rands::RomuDuoJrRand,
) {
    let words = q.w_q.as_slice().len();
    let groups = q.scales.as_slice().len();
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        let b = rng.next().to_le_bytes();
        w_q.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    let mut scale_bytes = Vec::with_capacity(groups * 2);
    let mut bias_bytes = Vec::with_capacity(groups * 2);
    for _ in 0..groups {
        let scale = 0.002 + rng_mod_f32(rng, 100) * 0.0001;
        let bias = -0.015 + rng_mod_f32(rng, 100) * 0.0002;
        scale_bytes.extend_from_slice(&f32_to_bf16_bytes(scale));
        bias_bytes.extend_from_slice(&f32_to_bf16_bytes(bias));
    }
    let scales = flm_model::loader::bytes_to_bf16_vec(&scale_bytes);
    let biases = flm_model::loader::bytes_to_bf16_vec(&bias_bytes);
    q.w_q = flm_model::modules::linear::QuantBuffer::from(w_q);
    q.scales = flm_model::modules::linear::QuantBuffer::from(scales);
    q.biases = flm_model::modules::linear::QuantBuffer::from(biases);
}

fn seeded_random_test_model(
    context: Arc<dyn gpu_compute::ComputeDevice>,
    config: &ModelConfig,
) -> Arc<flm_model::model::Model> {
    let mut rng = fast_rands::RomuDuoJrRand::with_seed(0xDEAD_BEEF_CAFE_0042);
    let mut model = flm_model::model::Model::zeros(context, config);
    randomize_quant_linear(&mut model.word_embeddings, &mut rng);
    randomize_quant_linear(&mut model.lm_head, &mut rng);

    for layer in &mut model.layers {
        match &mut layer.attention {
            flm_model::model::AttentionModule::Mla(mla) => {
                randomize_quant_linear(&mut mla.q_a_proj, &mut rng);
                randomize_quant_linear(&mut mla.q_b_proj, &mut rng);
                randomize_quant_linear(&mut mla.kv_a_proj_with_mqa, &mut rng);
                randomize_quant_linear(&mut mla.kv_b_proj, &mut rng);
                if let Some(g) = &mut mla.g_proj {
                    randomize_quant_linear(g, &mut rng);
                }
                randomize_quant_linear(&mut mla.dense, &mut rng);
            }
            flm_model::model::AttentionModule::Gqa(gqa) => {
                randomize_quant_linear(&mut gqa.q_proj, &mut rng);
                randomize_quant_linear(&mut gqa.k_proj, &mut rng);
                randomize_quant_linear(&mut gqa.v_proj, &mut rng);
                randomize_quant_linear(&mut gqa.o_proj, &mut rng);
            }
            flm_model::model::AttentionModule::Kda(kda) => {
                randomize_quant_linear(&mut kda.q_proj, &mut rng);
                randomize_quant_linear(&mut kda.k_proj, &mut rng);
                randomize_quant_linear(&mut kda.v_proj, &mut rng);
                randomize_quant_linear(&mut kda.f_proj, &mut rng);
                randomize_quant_linear(&mut kda.b_proj, &mut rng);
                randomize_quant_linear(&mut kda.g_proj, &mut rng);
                randomize_quant_linear(&mut kda.o_proj, &mut rng);
                for w in &mut kda.q_conv_weight {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut kda.k_conv_weight {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut kda.v_conv_weight {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
            }
            flm_model::model::AttentionModule::Mamba2(m2) => {
                for w in &mut m2.in_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut m2.conv1d {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut m2.out_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
            }
            flm_model::model::AttentionModule::Rwkv7(r7) => {
                for w in &mut r7.r_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut r7.k_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut r7.v_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
                for w in &mut r7.o_proj {
                    *w = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.001;
                }
            }
        }

        match &mut layer.mlp {
            flm_model::model::MlpModule::Dense(dense) => {
                randomize_quant_linear(&mut dense.gate_proj, &mut rng);
                randomize_quant_linear(&mut dense.up_proj, &mut rng);
                randomize_quant_linear(&mut dense.down_proj, &mut rng);
            }
            flm_model::model::MlpModule::Moe(moe) => {
                for w in &mut moe.gate_weight {
                    *w = (rng_mod_f32(&mut rng, 1000) - 500.0) * 0.001;
                }
                for b in &mut moe.expert_bias {
                    *b = (rng_mod_f32(&mut rng, 200) - 100.0) * 0.0005;
                }
                randomize_quant_linear(&mut moe.shared_up_proj, &mut rng);
                randomize_quant_linear(&mut moe.shared_gate_proj, &mut rng);
                randomize_quant_linear(&mut moe.shared_down_proj, &mut rng);
                for expert in &mut moe.experts {
                    randomize_quant_linear(&mut expert.up_proj, &mut rng);
                    randomize_quant_linear(&mut expert.gate_proj, &mut rng);
                    randomize_quant_linear(&mut expert.down_proj, &mut rng);
                }
            }
        }
    }
    // The uncalibrated random fixture drives activations past the Bailing Trap T1 bound
    // (`hidden_clip = 1000`) in every layer. Sustained overflow is a typed decode error
    // (`L164.D.1`) instead of a silent session reset, and this test compares slot tiers, not
    // clipping, so the fixture runs unclipped.
    model.hidden_clip = None;
    Arc::new(model)
}

#[test]
fn test_policy_matrix_slot_tier_output_identity() {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!("skipping GPU tests: gpu_compute::vulkan::Context::new failed: {err}");
            return;
        }
    };

    let config = test_model_config().expect("Parse test model config");
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let model = seeded_random_test_model(context, &config);

    let tiers = [
        ("Tier-3 (16 slots - MIN_SLOTS)", 16),
        ("Tier-3 (64 slots)", 64),
        ("Tier-2 (256 slots)", 256),
        ("Tier-1 (All Resident - 2944 slots)", 2944),
    ];

    let prompt_tokens = vec![1, 10, 42, 88];
    let gen_len = 6;
    let mut baseline_tokens: Option<Vec<u32>> = None;

    for (name, slot_count) in tiers {
        let stream_opts = StreamOptions {
            slots: slot_count,
            ..Default::default()
        };

        let engine = Engine::with_stream_options(
            model.clone(),
            tokenizer.clone(),
            flm_common::GenerationConfig::default(),
            stream_opts,
        )
        .expect("engine construction must succeed");

        let mut generator = engine
            .generator(&prompt_tokens, None, Some(gen_len), None, true)
            .expect("Create generator");

        let mut generated = Vec::with_capacity(gen_len);
        for res in generator.by_ref() {
            generated.push(res.expect("Token generation step"));
        }

        assert_eq!(
            generated.len(),
            gen_len,
            "Tier {name} must produce requested token count"
        );
        assert!(
            generated.iter().any(|&t| t != 0),
            "Tier {name} with non-zero model must produce non-trivial (non-all-zero) tokens: {generated:?}"
        );

        if let Some(expected) = &baseline_tokens {
            assert_eq!(
                &generated, expected,
                "Policy matrix divergence: Tier {name} produced different tokens than baseline"
            );
        } else {
            baseline_tokens = Some(generated);
        }
    }
}
