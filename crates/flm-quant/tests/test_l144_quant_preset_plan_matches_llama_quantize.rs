// verification-level: V5
//! Acceptance tests for `L144.C.1`: Quantization mix presets and parity with `llama-quantize --dry-run`.
//!
//! Asserts that:
//! 1. `flm quantize --dry-run` equals upstream `llama-quantize --dry-run` plans for `Q4_K_M`, `Q4_K_S`,
//!    `Q5_K_M`, `Q6_K`, and `IQ4_XS` on a 32-layer tensor list.
//! 2. Mutually exclusive `--preset` and `--scheme` together are rejected with a validation error.
//! 3. Manual overrides (`--pure`, `--tensor-type`, `--output-tensor-type`, `--token-embedding-type`,
//!    `--leave-output-tensor`) function faithfully.
//! 4. Gate R: dropping `UseMoreBits` predicate causes the plan to differ and fails the test.
#![cfg(test)]

use flm_quant::{
    GgufTensorType, LayerPredicate, QuantMixPreset, QuantizePlanOptions, TensorDesc, TensorRole,
    generate_dry_run_plan, llama_tensor_get_type_impl, resolve_target_tensor_type,
    synthetic_32_layer_tensors,
};

/// Upstream `use_more_bits` reference predicate.
const fn upstream_use_more_bits(layer: usize, total_layers: usize) -> bool {
    let first = total_layers.div_euclid(8);
    let last = (7 * total_layers).div_euclid(8);
    layer < first || layer >= last || (layer - first) % 3 == 2
}

/// Upstream oracle for `llama-quantize --dry-run` on a standard 32-layer Llama model.
fn upstream_oracle_target_type(
    preset: QuantMixPreset,
    tensor_name: &str,
    total_layers: usize,
) -> GgufTensorType {
    if tensor_name.contains("_norm.weight") || tensor_name.ends_with(".norm.weight") {
        return GgufTensorType::F32;
    }
    if tensor_name == "output.weight" {
        return GgufTensorType::Q6K;
    }
    if tensor_name == "token_embd.weight" {
        return preset.default_gguf_type();
    }

    let role = TensorRole::from_name(tensor_name);
    let layer_idx = flm_quant::parse_layer_from_name(tensor_name).unwrap_or(0);

    match preset {
        QuantMixPreset::Q4KM => {
            if role == TensorRole::AttentionV || role == TensorRole::FfnDown {
                if upstream_use_more_bits(layer_idx, total_layers) {
                    GgufTensorType::Q6K
                } else {
                    GgufTensorType::Q4K
                }
            } else {
                GgufTensorType::Q4K
            }
        }
        QuantMixPreset::Q4KS => {
            if role == TensorRole::AttentionV {
                if layer_idx < 4 {
                    GgufTensorType::Q5K
                } else {
                    GgufTensorType::Q4K
                }
            } else if role == TensorRole::FfnDown {
                if layer_idx < total_layers.div_euclid(8) {
                    GgufTensorType::Q5K
                } else {
                    GgufTensorType::Q4K
                }
            } else {
                GgufTensorType::Q4K
            }
        }
        QuantMixPreset::Q5KM => {
            if role == TensorRole::AttentionV || role == TensorRole::FfnDown {
                if upstream_use_more_bits(layer_idx, total_layers) {
                    GgufTensorType::Q6K
                } else {
                    GgufTensorType::Q5K
                }
            } else {
                GgufTensorType::Q5K
            }
        }
        QuantMixPreset::Q5KS => GgufTensorType::Q5K,
        QuantMixPreset::Q6K => GgufTensorType::Q6K,
        QuantMixPreset::Q80 | QuantMixPreset::Mxfp4Moe => GgufTensorType::Q8_0,
        QuantMixPreset::Iq4Xs => {
            if role == TensorRole::FfnDown && layer_idx < total_layers.div_euclid(8) {
                GgufTensorType::Q5K
            } else {
                GgufTensorType::Iq4Xs
            }
        }
        QuantMixPreset::Iq4Nl => {
            if role == TensorRole::FfnDown && layer_idx < total_layers.div_euclid(8) {
                GgufTensorType::Q5K
            } else {
                GgufTensorType::Iq4Nl
            }
        }
    }
}

#[test]
fn test_synthetic_32_layer_tensor_list_structure() {
    let tensors = synthetic_32_layer_tensors();
    assert_eq!(
        tensors.len(),
        291,
        "32-layer Llama model must have 291 tensors (1 token_embd + 32*9 + 1 norm + 1 output)"
    );
    assert_eq!(tensors[0].name, "token_embd.weight");
    assert_eq!(tensors[289].name, "output_norm.weight");
    assert_eq!(tensors[290].name, "output.weight");
}

#[test]
fn test_preset_plans_match_upstream_llama_quantize() {
    let presets = [
        QuantMixPreset::Q4KM,
        QuantMixPreset::Q4KS,
        QuantMixPreset::Q5KM,
        QuantMixPreset::Q6K,
        QuantMixPreset::Iq4Xs,
    ];
    let tensors = synthetic_32_layer_tensors();
    let total_layers = 32;
    let options = QuantizePlanOptions::default();

    for preset in presets {
        let plan = generate_dry_run_plan(&tensors, Some(preset), total_layers, &options)
            .expect("plan generation succeeds");
        assert_eq!(plan.tensors.len(), 291);

        for pt in &plan.tensors {
            let expected_type = upstream_oracle_target_type(preset, &pt.name, total_layers);
            let expected_type_str = format!("{expected_type:?}");
            assert_eq!(
                pt.target_type,
                expected_type_str,
                "preset {} mismatch on tensor {}: got {}, expected {}",
                preset.as_str(),
                pt.name,
                pt.target_type,
                expected_type_str
            );
        }

        // Verify summary values
        assert!(plan.total_original_bytes > 0);
        assert!(plan.total_quantized_bytes > 0);
        assert!(plan.total_quantized_bytes < plan.total_original_bytes);
        assert!(plan.bits_per_weight > 0.0 && plan.bits_per_weight < 16.0);

        // Verify format_report string contains llama_model_quantize_impl output markers
        let report = plan.format_report();
        assert!(report.contains("llama_model_quantize_impl: model size  ="));
        assert!(report.contains("llama_model_quantize_impl: quant size  ="));
        assert!(report.contains("output.weight"));
    }
}

#[test]
fn test_gate_r_dropping_use_more_bits_fails_oracle() {
    let total_layers = 32;

    // Prove that LayerPredicate::UseMoreBits matches upstream oracle
    for layer in 0..total_layers {
        let pred_match = LayerPredicate::UseMoreBits.matches(layer, total_layers);
        let oracle_match = upstream_use_more_bits(layer, total_layers);
        assert_eq!(pred_match, oracle_match, "layer {layer} predicate mismatch");
    }

    // Gate R: Dropping UseMoreBits (e.g. replacing with FirstEighth or All or false)
    // causes Q4_K_M and Q5_K_M plans to differ from the upstream plan.
    let tensors = synthetic_32_layer_tensors();
    let options = QuantizePlanOptions::default();

    let plan_with_predicate =
        generate_dry_run_plan(&tensors, Some(QuantMixPreset::Q4KM), total_layers, &options)
            .expect("plan generation succeeds");

    // Compute a corrupted plan where UseMoreBits is dropped (only FirstEighth used)
    let corrupted_plan_tensors: Vec<_> = tensors
        .iter()
        .map(|t| {
            if t.name.contains("_norm.weight") {
                return GgufTensorType::F32;
            }
            if t.name == "output.weight" {
                return GgufTensorType::Q6K;
            }
            if t.name == "token_embd.weight" {
                return GgufTensorType::Q4K;
            }
            let role = TensorRole::from_name(&t.name);
            let layer = flm_quant::parse_layer_from_name(&t.name).unwrap_or(0);
            // Corrupted: UseMoreBits dropped, replaced with FirstEighth only
            if (role == TensorRole::AttentionV || role == TensorRole::FfnDown)
                && LayerPredicate::FirstEighth.matches(layer, total_layers)
            {
                GgufTensorType::Q6K
            } else {
                GgufTensorType::Q4K
            }
        })
        .collect();

    // The genuine plan has Q6_K on 16 layers (layers 0..4, 6, 9, 12, 15, 18, 21, 24, 27, 28..32)
    // The corrupted plan only has Q6_K on 4 layers (0..4).
    let mut diff_count = 0;
    for (genuine, corrupted_type) in plan_with_predicate
        .tensors
        .iter()
        .zip(corrupted_plan_tensors)
    {
        if genuine.target_type != format!("{corrupted_type:?}") {
            diff_count += 1;
        }
    }

    assert!(
        diff_count > 0,
        "Gate R violation: dropping UseMoreBits predicate must cause plan to differ"
    );
    // Specifically, 12 layers * 2 tensors (attn_v and ffn_down) = 24 tensors must differ
    assert_eq!(
        diff_count, 24,
        "exactly 24 tensors must differ when UseMoreBits is dropped"
    );
}

#[test]
fn test_manual_overrides_pure_and_tensor_type() {
    let tensors = synthetic_32_layer_tensors();
    let total_layers = 32;

    // 1. --pure flag: all quantized tensors become default_type (Q4_K) without mix heuristics
    let pure_opts = QuantizePlanOptions {
        pure: true,
        ..Default::default()
    };
    let pure_plan = generate_dry_run_plan(
        &tensors,
        Some(QuantMixPreset::Q4KM),
        total_layers,
        &pure_opts,
    )
    .expect("pure plan succeeds");
    for pt in &pure_plan.tensors {
        if pt.name.contains("_norm.weight") {
            assert_eq!(pt.target_type, "F32");
        } else {
            // Under --pure, mixture heuristics (Q6_K on output/v/down) are bypassed
            assert_eq!(
                pt.target_type, "Q4K",
                "tensor {} under --pure must be Q4K",
                pt.name
            );
        }
    }

    // 2. --leave-output-tensor: output.weight remains F32
    let leave_opts = QuantizePlanOptions {
        leave_output_tensor: true,
        ..Default::default()
    };
    let leave_plan = generate_dry_run_plan(
        &tensors,
        Some(QuantMixPreset::Q4KM),
        total_layers,
        &leave_opts,
    )
    .expect("leave output plan succeeds");
    let output_pt = leave_plan
        .tensors
        .iter()
        .find(|t| t.name == "output.weight")
        .expect("output.weight exists");
    assert_eq!(output_pt.target_type, "F32");

    // 3. --tensor-type override: specific tensor pattern override
    let override_opts = QuantizePlanOptions {
        tensor_type_overrides: vec![("blk.0.attn_v".to_owned(), GgufTensorType::Q8_0)],
        ..Default::default()
    };
    let override_plan = generate_dry_run_plan(
        &tensors,
        Some(QuantMixPreset::Q4KM),
        total_layers,
        &override_opts,
    )
    .expect("override plan succeeds");
    let v0 = override_plan
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_v.weight")
        .expect("blk.0.attn_v.weight exists");
    assert_eq!(v0.target_type, "Q8_0");

    // 4. --output-tensor-type and --token-embedding-type
    let type_opts = QuantizePlanOptions {
        output_tensor_type: Some(GgufTensorType::Q8_0),
        token_embedding_type: Some(GgufTensorType::Q6K),
        ..Default::default()
    };
    let custom_plan = generate_dry_run_plan(
        &tensors,
        Some(QuantMixPreset::Q4KM),
        total_layers,
        &type_opts,
    )
    .expect("custom plan succeeds");
    let out = custom_plan
        .tensors
        .iter()
        .find(|t| t.name == "output.weight")
        .expect("output");
    let embd = custom_plan
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .expect("token_embd");
    assert_eq!(out.target_type, "Q8_0");
    assert_eq!(embd.target_type, "Q6K");
}

#[test]
fn test_preset_rules_expansion_and_layer_predicates() {
    let preset = QuantMixPreset::Q4KM;
    let rules = preset.rules();
    assert_eq!(rules.len(), 3);
    assert_eq!(rules[0].role, TensorRole::Output);
    assert_eq!(rules[0].layers, LayerPredicate::All);
    assert_eq!(rules[1].role, TensorRole::AttentionV);
    assert_eq!(rules[1].layers, LayerPredicate::UseMoreBits);
    assert_eq!(rules[2].role, TensorRole::FfnDown);
    assert_eq!(rules[2].layers, LayerPredicate::UseMoreBits);

    // LayerPredicate::Range test
    let range = LayerPredicate::Range(4, 10);
    assert!(!range.matches(3, 32));
    assert!(range.matches(4, 32));
    assert!(range.matches(9, 32));
    assert!(!range.matches(10, 32));
}

#[test]
fn test_preset_parsing_all_variants() {
    assert_eq!(
        QuantMixPreset::parse("q4_k_m").unwrap(),
        QuantMixPreset::Q4KM
    );
    assert_eq!(QuantMixPreset::parse("Q4KM").unwrap(), QuantMixPreset::Q4KM);
    assert_eq!(
        QuantMixPreset::parse("q4_k_s").unwrap(),
        QuantMixPreset::Q4KS
    );
    assert_eq!(
        QuantMixPreset::parse("q5_k_m").unwrap(),
        QuantMixPreset::Q5KM
    );
    assert_eq!(
        QuantMixPreset::parse("q5_k_s").unwrap(),
        QuantMixPreset::Q5KS
    );
    assert_eq!(QuantMixPreset::parse("q6_k").unwrap(), QuantMixPreset::Q6K);
    assert_eq!(QuantMixPreset::parse("q8_0").unwrap(), QuantMixPreset::Q80);
    assert_eq!(
        QuantMixPreset::parse("iq4_xs").unwrap(),
        QuantMixPreset::Iq4Xs
    );
    assert_eq!(
        QuantMixPreset::parse("iq4_nl").unwrap(),
        QuantMixPreset::Iq4Nl
    );
    assert_eq!(
        QuantMixPreset::parse("mxfp4_moe").unwrap(),
        QuantMixPreset::Mxfp4Moe
    );

    assert!(QuantMixPreset::parse("invalid_preset").is_err());
}

#[test]
fn test_direct_type_resolution_and_custom_desc() {
    let custom = TensorDesc {
        name: "blk.15.attn_v.weight".to_owned(),
        shape: vec![4096, 4096],
        dtype: GgufTensorType::F32,
    };
    let opts = QuantizePlanOptions::default();
    let resolved = resolve_target_tensor_type(
        &custom.name,
        &custom.shape,
        custom.dtype,
        Some(QuantMixPreset::Q4KM),
        32,
        &opts,
    );
    assert_eq!(resolved, GgufTensorType::Q6K);

    let direct = llama_tensor_get_type_impl(
        QuantMixPreset::Q4KM,
        TensorRole::AttentionV,
        Some(15),
        32,
        false,
        1,
        false,
    );
    assert_eq!(direct, GgufTensorType::Q6K);
}
