// verification-level: V5
//! Search verdicts come from what a checkpoint declares, never from what its repository is called.

use std::error::Error;

use flm_get::{
    FlmCompatibilityVerdict, enrich_summary_from_config_json, parse_hub_model_single_json,
};

fn verdict(json: &str) -> Result<FlmCompatibilityVerdict, Box<dyn Error>> {
    Ok(parse_hub_model_single_json(json.as_bytes())?.compatibility)
}

fn supported(arch: &str) -> FlmCompatibilityVerdict {
    FlmCompatibilityVerdict::Supported {
        arch: arch.to_owned(),
    }
}

#[test]
fn owner_and_model_names_are_not_evidence_of_support() -> Result<(), Box<dyn Error>> {
    for json in [
        r#"{"id":"mistralai/Chonk-95B","tags":["vLLM"],"siblings":[{"rfilename":"params.json"},{"rfilename":"model-00001-of-00002.safetensors"}]}"#,
        r#"{"id":"someone/Mistral-Tune-7B","tags":["safetensors","mistral"],"siblings":[{"rfilename":"model.safetensors"}]}"#,
        r#"{"id":"mistralai/Chonk-95B-GGUF","tags":["gguf"],"siblings":[{"rfilename":"m-Q4_K_M.gguf"}],"gguf":{"architecture":"chonk"}}"#,
        r#"{"id":"someone/Qwen3-Next-Gen-GGUF","tags":["gguf"],"siblings":[{"rfilename":"m-Q4_K_M.gguf"}],"gguf":{"architecture":"brandnew"}}"#,
    ] {
        assert_eq!(
            verdict(json)?,
            FlmCompatibilityVerdict::InspectRequired,
            "{json}"
        );
    }
    Ok(())
}

#[test]
fn an_unknown_class_overrides_a_familiar_model_type_and_name() -> Result<(), Box<dyn Error>> {
    let swa = r#"{"id":"o/Qwen3-Variant","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3","architectures":["SwaVariantForCausalLM"]}}"#;
    assert_eq!(verdict(swa)?, FlmCompatibilityVerdict::InspectRequired);
    let switch = r#"{"id":"o/granite-switch","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"granite_switch","architectures":["GraniteSwitchForCausalLM"]}}"#;
    assert_eq!(verdict(switch)?, FlmCompatibilityVerdict::InspectRequired);
    let granite = switch
        .replace("GraniteSwitchForCausalLM", "GraniteForCausalLM")
        .replace("granite_switch", "granite");
    assert_eq!(verdict(&granite)?, supported("granite"));
    Ok(())
}

#[test]
fn glm_5_versions_follow_their_declared_architecture() -> Result<(), Box<dyn Error>> {
    let glm = |model_type: &str, class: &str| {
        format!(
            r#"{{"id":"o/GLM-5.x","tags":["safetensors"],"siblings":[{{"rfilename":"model.safetensors"}}],"config":{{"model_type":"{model_type}","architectures":["{class}"]}}}}"#
        )
    };
    assert_eq!(
        verdict(&glm("glm_moe_dsa", "GlmMoeDsaForCausalLM"))?,
        supported("deepseek")
    );
    assert_eq!(
        verdict(&glm("glm5_next", "Glm5NextForConditionalGeneration"))?,
        supported("glm5_next")
    );
    assert!(matches!(
        verdict(&glm("glm_loop", "GlmLoopForConditionalGeneration"))?,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));
    let gguf = r#"{"id":"o/GLM-5.x-GGUF","tags":["gguf"],"siblings":[{"rfilename":"m-Q4_K_M.gguf"}],"gguf":{"architecture":"glm-loop"}}"#;
    assert!(matches!(
        verdict(gguf)?,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));
    Ok(())
}

#[test]
fn gguf_weights_go_by_their_own_metadata_not_by_config_json() -> Result<(), Box<dyn Error>> {
    let json = r#"{"id":"o/Model-GGUF","tags":["gguf"],"siblings":[{"rfilename":"m-Q4_K_M.gguf"}],"config":{"model_type":"qwen3"},"gguf":{"architecture":"brandnew"}}"#;
    assert_eq!(verdict(json)?, FlmCompatibilityVerdict::InspectRequired);
    let llama = json.replace("brandnew", "llama");
    assert_eq!(
        verdict(&llama)?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "llama".to_owned(),
            bits: 4,
        }
    );
    Ok(())
}

#[test]
fn strata_trunks_are_supported_only_as_a_complete_pack() -> Result<(), Box<dyn Error>> {
    let pack = r#"{"id":"o/Pack","tags":["gguf"],"siblings":[{"rfilename":"model-skeleton.gguf"},{"rfilename":"experts.bin"}],"gguf":{"architecture":"qwen4exp"}}"#;
    assert_eq!(verdict(pack)?, supported("qwen4_exp"));
    let plain = pack.replace(r#",{"rfilename":"experts.bin"}"#, "");
    assert_eq!(verdict(&plain)?, FlmCompatibilityVerdict::InspectRequired);
    Ok(())
}

#[test]
fn full_config_withdraws_support_claimed_from_the_listing() -> Result<(), Box<dyn Error>> {
    let mut summary = parse_hub_model_single_json(
        br#"{"id":"o/M","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen3"}}"#,
    )?;
    assert_eq!(summary.compatibility, supported("qwen3"));
    enrich_summary_from_config_json(
        &mut summary,
        br#"{"model_type":"qwen3","architectures":["SwaVariantForCausalLM"]}"#,
    );
    assert_eq!(
        summary.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );
    Ok(())
}

#[test]
fn mixed_bit_mlx_affine_checkpoints_stay_supported() -> Result<(), Box<dyn Error>> {
    // Layout of the published oQ checkpoints: plain MLX affine, with per-layer bits and groups.
    let json = r#"{"id":"o/Model-oQ4e-mtp","tags":["safetensors","mlx"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"quantization":{"group_size":64,"bits":4,"mode":"affine","a":{"bits":4,"group_size":32,"mode":"affine"},"b":{"bits":8,"group_size":128,"mode":"affine"},"c":{"bits":6,"group_size":64,"mode":"affine"}}}}"#;
    assert_eq!(
        verdict(json)?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "qwen4_moe".to_owned(),
            bits: 4,
        }
    );
    Ok(())
}

#[test]
fn trellis_coded_oqh_checkpoints_are_rejected() -> Result<(), Box<dyn Error>> {
    let listed = r#"{"id":"o/Model-oQ6h","tags":["safetensors","mlx","oqh-trellis"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"qwen4_moe","quantization_config":{"bits":6}}}"#;
    assert!(matches!(
        verdict(listed)?,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));

    let untagged_json = listed.replace(r#","oqh-trellis""#, "");
    assert!(!verdict(&untagged_json)?.is_compatible());

    let renamed = untagged_json.replace("-oQ6h", "-6bit");
    let mut untagged = parse_hub_model_single_json(renamed.as_bytes())?;
    assert!(untagged.compatibility.is_compatible());
    enrich_summary_from_config_json(
        &mut untagged,
        br#"{"model_type":"qwen4_moe","quantization":{"group_size":64,"bits":6,"mode":"affine"},"omlx_oqh":{"version":2,"tensors":{"a":{"code":"t6"}}}}"#,
    );
    assert!(!untagged.compatibility.is_compatible());
    Ok(())
}

#[test]
fn draft_only_repositories_are_rejected_for_every_draft_method() -> Result<(), Box<dyn Error>> {
    for method in ["DFlash2", "DSpark", "DSpine", "DSpine2-b8", "EAGLE3"] {
        let json = format!(
            r#"{{"id":"o/Model-{method}","tags":["safetensors"],"siblings":[{{"rfilename":"model.safetensors"}}],"config":{{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}}}}"#
        );
        assert!(
            matches!(verdict(&json)?, FlmCompatibilityVerdict::Unsupported { .. }),
            "{method}"
        );
    }
    Ok(())
}

#[test]
fn a_full_model_tagged_with_its_draft_method_stays_supported() -> Result<(), Box<dyn Error>> {
    let json = r#"{"id":"o/Model-GGUF","tags":["gguf","dflash2"],"siblings":[{"rfilename":"Model-Q4_K_M.gguf"},{"rfilename":"dflash2-Model.gguf"}],"gguf":{"architecture":"llama"}}"#;
    assert_eq!(
        verdict(json)?,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "llama".to_owned(),
            bits: 4,
        }
    );
    Ok(())
}

#[test]
fn bailing_v3_3_and_compressed_indexers_are_rejected() -> Result<(), Box<dyn Error>> {
    let listed = r#"{"id":"o/Model-V33","tags":["safetensors","bailing_moe_v3_vl"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"bailing_moe_v3_vl","architectures":["BailingMoeV3VLForConditionalGeneration"],"auto_map":{"AutoConfig":"configuration_bailing_moe_v3_3.BailingMoeV3VLConfig"}}}"#;
    assert!(matches!(
        verdict(listed)?,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));

    let base = r#"{"id":"o/Model-V3","tags":["safetensors","bailing_moe_v3_vl"],"siblings":[{"rfilename":"model.safetensors"}],"config":{"model_type":"bailing_moe_v3_vl","architectures":["BailingMoeV3VLForConditionalGeneration"]}}"#;
    let mut summary = parse_hub_model_single_json(base.as_bytes())?;
    assert!(summary.compatibility.is_compatible());
    enrich_summary_from_config_json(
        &mut summary,
        br#"{"model_type":"bailing_moe_v3_vl","text_config":{"index_compress_ratio":4}}"#,
    );
    assert!(matches!(
        summary.compatibility,
        FlmCompatibilityVerdict::Unsupported { .. }
    ));
    Ok(())
}

#[test]
fn mixed_nvfp4_repo_with_supported_gguf_remains_supported() -> Result<(), Box<dyn Error>> {
    let mixed = r#"{"id":"o/Multi-Quant","tags":["safetensors","gguf","nvfp4"],"siblings":[{"rfilename":"BF16/model.safetensors"},{"rfilename":"Model-Q4_K_M.gguf"}],"gguf":{"architecture":"muse-glimmer"}}"#;
    assert!(verdict(mixed)?.is_compatible());

    let unsupported_gguf = r#"{"id":"o/Multi-Bad","tags":["safetensors","gguf","nvfp4"],"siblings":[{"rfilename":"model.safetensors"},{"rfilename":"Model-Q4_K_M.gguf"}],"gguf":{"architecture":"nemochonk"}}"#;
    assert!(!verdict(unsupported_gguf)?.is_compatible());
    Ok(())
}
