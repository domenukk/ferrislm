//! Unit tests for `flm_model::loader` `SafeTensors` weight schemes and mobile UMA trunk budgets.

use std::collections::BTreeMap;

use flm_common::{DType, KvPrecision, QuantScheme, Shape, WeightScheme};
use flm_ops::{
    KernelRegistry,
    kernels::mxfp4_fp8::{KERNEL_QMV_FP8_E4M3, KERNEL_QMV_MXFP4},
};
use flm_safetensors::{DeclaredTensor, SafeTensorsWriter};

use super::*;
use crate::error::ModelError;

const TEST_FP8_BLOCK: usize = 128;

#[test]
fn test_load_time_unsupported_weight_scheme_kernel_error() {
    let guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = flm_testkit::gpu::devices_under_test()
        .into_iter()
        .find(|d| d.name == flm_testkit::gpu::DEVICE_NAME_VULKAN)
        .map(|d| d.device)
    else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let mut registry =
        KernelRegistry::new(dev).expect("KernelRegistry::new should succeed on Vulkan Context");

    let mxfp4_scheme = WeightScheme::from(QuantScheme::Mxfp4);
    let fp8_scheme = WeightScheme::from(QuantScheme::Fp8E4m3 {
        block_size: TEST_FP8_BLOCK,
    });

    assert!(validate_weight_scheme_on_registry(mxfp4_scheme, &registry).is_ok());
    assert!(validate_weight_scheme_on_registry(fp8_scheme, &registry).is_ok());

    registry.disable_kernel(KERNEL_QMV_MXFP4);
    let mxfp4_err = validate_weight_scheme_on_registry(mxfp4_scheme, &registry)
        .expect_err("disabled qmv_mxfp4_kernel must fail at load time");
    assert!(matches!(
        mxfp4_err,
        ModelError::UnsupportedWeightSchemeKernel {
            scheme: WeightScheme::Mxfp4,
            missing_kernel: KERNEL_QMV_MXFP4,
        }
    ));
    assert!(mxfp4_err.to_string().contains(KERNEL_QMV_MXFP4));

    registry.disable_kernel(KERNEL_QMV_FP8_E4M3);
    let fp8_err = validate_weight_scheme_on_registry(fp8_scheme, &registry)
        .expect_err("disabled qmv_fp8_e4m3_kernel must fail at load time");
    assert!(matches!(
        fp8_err,
        ModelError::UnsupportedWeightSchemeKernel {
            scheme: WeightScheme::Fp8E4m3 {
                block: TEST_FP8_BLOCK
            },
            missing_kernel: KERNEL_QMV_FP8_E4M3,
        }
    ));
    assert!(fp8_err.to_string().contains(KERNEL_QMV_FP8_E4M3));
    drop(guard);
}

#[test]
fn test_default_kv_precision_is_f32() {
    assert_eq!(KvPrecision::default(), KvPrecision::F32);
}

#[test]
fn test_safetensors_loader_validates_weight_schemes_and_loads_affine8() {
    let mut spec =
        ModelConfig::from_json_str(include_str!("../../../../models/flm-tiny/config.json"))
            .expect("parse flm-tiny ModelConfig")
            .to_spec();

    for (supported, expected_gs) in [
        (
            QuantScheme::Plain { dtype: DType::BF16 },
            crate::constants::QUANT_GROUP_SIZE,
        ),
        (QuantScheme::Affine4Bit { group_size: 32 }, 32),
        (QuantScheme::Awq4 { group_size: 64 }, 64),
        (QuantScheme::Affine8Bit { group_size: 64 }, 64),
        (QuantScheme::Mxfp4, crate::constants::QUANT_GROUP_SIZE),
        (
            QuantScheme::Fp8E4m3 {
                block_size: TEST_FP8_BLOCK,
            },
            crate::constants::QUANT_GROUP_SIZE,
        ),
    ] {
        spec.quant = supported;
        assert_eq!(
            validate_and_resolve_quant_group_size(&spec)
                .expect("SafeTensors weight scheme must be supported"),
            expected_gs
        );
    }

    for gguf_only in [
        QuantScheme::Q4K,
        QuantScheme::Q6K,
        QuantScheme::Q5K,
        QuantScheme::Q3K,
        QuantScheme::Q2K,
        QuantScheme::Iq4Nl,
        QuantScheme::Iq4Xs,
    ] {
        spec.quant = gguf_only;
        let err = validate_and_resolve_quant_group_size(&spec)
            .expect_err("SafeTensors loader must reject GGUF-only superblock schemes");
        assert!(
            err.to_string().contains("missing kernel"),
            "expected UnsupportedWeightSchemeKernel error, got: {err}"
        );
    }
}

fn build_affine8_test_archive(
    out_f: usize,
    in_f: usize,
    q8: &flm_quant::Affine8QuantizedMat,
) -> (Arc<SafeTensors>, Vec<f32>, Vec<f32>) {
    let scales_bf16: Vec<half::bf16> = q8
        .scales
        .iter()
        .copied()
        .map(half::bf16::from_f32)
        .collect();
    let biases_bf16: Vec<half::bf16> = q8
        .biases
        .iter()
        .copied()
        .map(half::bf16::from_f32)
        .collect();
    let decls = vec![
        DeclaredTensor::new(
            "proj.weight",
            DType::U32,
            Shape::new(&[out_f, in_f.div_euclid(4)]).expect("w shape"),
        )
        .expect("w decl"),
        DeclaredTensor::new(
            "proj.scales",
            DType::BF16,
            Shape::new(&[out_f, 1]).expect("s shape"),
        )
        .expect("s decl"),
        DeclaredTensor::new(
            "proj.biases",
            DType::BF16,
            Shape::new(&[out_f, 1]).expect("b shape"),
        )
        .expect("b decl"),
    ];
    let mut archive = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut archive, decls, BTreeMap::new()).expect("writer");
    writer
        .write_tensor("proj.weight", bytemuck::cast_slice(&q8.w_q))
        .expect("write weight");
    writer
        .write_tensor("proj.scales", bytemuck::cast_slice(&scales_bf16))
        .expect("write scales");
    writer
        .write_tensor("proj.biases", bytemuck::cast_slice(&biases_bf16))
        .expect("write biases");
    let _receipt = writer.finish().expect("finish safetensors");
    let st = Arc::new(SafeTensors::from_bytes(&archive).expect("parse st"));
    let scales_f32 = scales_bf16
        .iter()
        .copied()
        .map(half::bf16::to_f32)
        .collect();
    let biases_f32 = biases_bf16
        .iter()
        .copied()
        .map(half::bf16::to_f32)
        .collect();
    (st, scales_f32, biases_f32)
}

#[test]
fn test_safetensors_loader_decodes_affine8_projection() {
    let out_f = 2usize;
    let in_f = 64usize;
    let weights_f32: Vec<f32> = (0..out_f * in_f)
        .map(|idx| {
            let rem = u8::try_from(idx % 17).expect("remainder < 17 fits u8");
            (f32::from(rem) - 8.0) * 0.125
        })
        .collect();
    let q8 = flm_quant::quantize_affine8(
        &weights_f32,
        out_f,
        in_f,
        64,
        flm_quant::Estimator::RoundToNearest,
    )
    .expect("quantize_affine8");
    let (st, scales_bf16_f32, biases_bf16_f32) = build_affine8_test_archive(out_f, in_f, &q8);
    let linear = load_quant_linear(&st, "proj", in_f, out_f, 64)
        .expect("load_quant_linear on Affine8 SafeTensors");
    match linear.repacked_tile_4x8() {
        Some(crate::modules::linear::RepackedTiles::Affine8(mat)) => {
            assert_eq!(
                mat.w_q, q8.w_q,
                "Affine8 w_q must be preserved bit-identically"
            );
        }
        other => panic!("expected lossless RepackedTiles::Affine8, got {other:?}"),
    }
    let x = vec![0.5_f32; in_f];
    let mut ref_out = vec![0.0_f32; out_f];
    flm_quant::qmv_affine8(
        &q8.w_q,
        &scales_bf16_f32,
        &biases_bf16_f32,
        &x,
        flm_quant::QuantizedShape {
            out_features: out_f,
            in_features: in_f,
            group_size: 64,
        },
        &mut ref_out,
    )
    .expect("reference qmv_affine8");

    let mut cpu_output = vec![0.0_f32; out_f];
    linear.forward(&x, &mut cpu_output);
    for (row, (&got, &expected)) in cpu_output.iter().zip(&ref_out).enumerate() {
        assert!(
            (got - expected).abs() < 1e-4,
            "Lossless Affine8 CPU row {row} mismatch: got {got}, expected {expected}"
        );
    }
    let mut row1_only = [0.0_f32; 1];
    linear.forward_row_range(1, 1, &x, &mut row1_only);
    assert!(
        (row1_only[0] - cpu_output[1]).abs() < 1e-6,
        "forward_row_range(1, 1) must match row 1 without full-matrix evaluation"
    );

    if let Some(dev) = flm_testkit::gpu::devices_under_test()
        .into_iter()
        .find(|d| d.name == flm_testkit::gpu::DEVICE_NAME_VULKAN)
        .map(|d| d.device)
    {
        let registry = KernelRegistry::new(dev).expect("KernelRegistry::new on Vulkan");
        let mut vulkan_output = vec![0.0_f32; out_f];
        let plan = linear
            .forward_gpu(&registry, &x, 1, &mut vulkan_output)
            .expect("native Affine8 forward_gpu");
        tracing::debug!(?plan, "executed native Affine8 forward_gpu");
        for (row, (&got, &expected)) in vulkan_output.iter().zip(&ref_out).enumerate() {
            assert!(
                (got - expected).abs() < 1e-3,
                "Lossless Affine8 GPU row {row} mismatch: got {got}, expected {expected}"
            );
        }
    } else {
        tracing::warn!("Skipping Vulkan GPU Affine8 forward check: no Vulkan device available");
    }
}

#[test]
fn test_estimate_gpu_trunk_execution_bytes_separates_edge0_8b_from_edge0_35b_on_mobile_uma() {
    let mut layers_8b = Vec::with_capacity(24);
    for i in 0..24 {
        let attn_cfg = u16::from(i % 4 == 0);
        let mlp_cfg = u16::from(i != 0);
        layers_8b.push(LayerPlan {
            layer_idx: flm_common::LayerIdx::new(i),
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
    let spec_8b = ModelSpec {
        arch: flm_common::ArchId::BAILING,
        dims: flm_common::Dims {
            hidden_size: 1536,
            vocab_size: 156_928,
            num_hidden_layers: 24,
            max_position_embeddings: 131_072,
            tie_word_embeddings: false,
        },
        layers: layers_8b,
        attn_cfgs: vec![
            AttentionSpec::Kda(flm_common::KdaSpec {
                num_heads: flm_common::HeadCount::new(16),
                head_dim: 128,
                conv_kernel_size: 4,
                conv_dim: 2048,
            }),
            AttentionSpec::Mla(flm_common::MlaSpec {
                q_lora_rank: 256,
                kv_lora_rank: 512,
                qk_nope_head_dim: 128,
                qk_rope_head_dim: 64,
                v_head_dim: 128,
                num_heads: flm_common::HeadCount::new(16),
            }),
        ],
        mlp_cfgs: vec![
            MlpSpec::Dense(flm_common::DenseMlpSpec {
                intermediate: 4608,
                act: flm_common::ActKind::Silu,
            }),
            MlpSpec::Moe(flm_common::MoeSpec {
                n_routed: flm_common::ExpertCount::new(128),
                top_k: flm_common::ExpertCount::new(8),
                shared: Some(flm_common::SharedExpertSpec {
                    intermediate: 512,
                    gated: false,
                }),
                intermediate: 512,
                act: flm_common::ActKind::Swiglu,
                routing: RoutingSpec::SigmoidGroupTopK(Box::new(
                    flm_common::SigmoidGroupTopKSpec {
                        n_group: 8,
                        topk_group: 4,
                        expert_bias: true,
                        scaling: 2.5,
                        norm_topk: true,
                    },
                )),
                layout: flm_common::ExpertLayout::Stacked,
            }),
        ],
        rope: flm_common::RopeSpec {
            theta: 6_000_000.0,
            style: flm_common::RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: flm_common::RopeScaling::None,
        },
        norm: flm_common::NormSpec {
            eps: 1e-6,
            kind: flm_common::NormKind::RmsNorm,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: flm_common::ResidencyPolicy::StreamedExperts(
            flm_common::StreamOptions::with_slots(64),
        ),
        quirks: flm_common::ArchQuirks::default(),
    };

    let edge0_35b_cfg = serde_json::json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "attn_output_gate": true,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "vocab_size": 248_320,
            "max_position_embeddings": 262_144,
            "rope_theta": 10_000_000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false
        },
        "quantization": { "bits": 4, "group_size": 64, "mode": "affine" }
    });
    let arch_35b = crate::arch::ArchRegistry::resolve(None, &edge0_35b_cfg)
        .expect("resolve Qwen3_5MoeForConditionalGeneration");
    let spec_35b = arch_35b
        .spec(&edge0_35b_cfg)
        .expect("build Edge0-35B-A3B-preview ModelSpec");

    let mobile_uma_avail_bytes: u64 = 2_450_000_000;
    let est_8b = estimate_gpu_trunk_execution_bytes(&spec_8b);
    let est_35b = estimate_gpu_trunk_execution_bytes(&spec_35b);

    assert!(
        est_8b < mobile_uma_avail_bytes,
        "Edge0-8B-A1B-preview ({est_8b} B) must fit within 2.45 GB mobile unified-memory budget to run on GPU"
    );
    assert!(
        est_35b > 2_850_000_000,
        "Edge0-35B-A3B-preview ({est_35b} B) must exceed mobile 2.45-2.80 GB budget so trunk streams safely on CPU without Jetsam"
    );
    assert!(
        est_35b < 4_000_000_000,
        "Edge0-35B-A3B-preview ({est_35b} B) must remain below desktop GPU budgets"
    );
}
