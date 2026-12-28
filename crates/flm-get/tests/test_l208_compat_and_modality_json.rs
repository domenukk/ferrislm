// verification-level: V5
#![forbid(unsafe_code)]
//! Track L208.C `flm-get` honest compatibility verdicts and JSON modality serialization tests.
#![cfg(test)]

use std::error::Error;

use flm_get::{
    FlmCompatibilityVerdict, HubModelSummary, HubSearchQuery, ModelModalityCapabilities,
    enrich_summary_from_config_json, parse_hub_model_single_json, parse_hub_models_search_json,
};

#[test]
fn test_l208_all_supported_dec_2026_models_and_fail_closed_rejections() -> Result<(), Box<dyn Error>>
{
    let payload = br#"[
        {"id":"Qwen/Qwen3-TTS-12Hz-0.6B-Base","pipeline_tag":"text-to-speech","tags":["safetensors","qwen3_tts"],"siblings":[{"rfilename":"model.safetensors","size":1200000000}],"config":{"model_type":"qwen3_tts","architectures":["Qwen3TTSForConditionalGeneration"],"talker_config":{"vocab_size":3072}}},
        {"id":"sensenova/SenseNova-U1.6-8B-MoT","pipeline_tag":"text-to-image","tags":["safetensors","neo_chat"],"siblings":[{"rfilename":"model-00001-of-00008.safetensors","size":4000000000}],"config":{"model_type":"neo_chat","architectures":["NEOChatModel"],"vision_config":{"patch_size":16},"base_image_seq_len":64}},
        {"id":"black-forest-labs/flung-8b","pipeline_tag":"text-generation","tags":["safetensors","flung"],"siblings":[{"rfilename":"model.safetensors","size":18000000000}],"config":{"model_type":"flung","architectures":["FlungModel"]}},
        {"id":"salesforce-sovereign-intelligence/SOV-Omni-1-Mini","pipeline_tag":"audio-text-to-text","tags":["safetensors","ultravox"],"siblings":[{"rfilename":"model-00001-of-00014.safetensors","size":4000000000}],"config":{"model_type":"ultravox","architectures":["UltravoxModel"],"audio_config":{"num_mel_bins":128}}},
        {"id":"baidu/Unlimited-SVG","pipeline_tag":"image-text-to-text","tags":["safetensors","deepseek_vl_v2"],"siblings":[{"rfilename":"model-00001-of-000001.safetensors","size":6672212480}],"config":{"model_type":"deepseek_vl_v2","architectures":["UnlimitedSVGForCausalLM","DeepseekOCRForCausalLM"],"vision_config":{"image_size":1024}}},
        {"id":"LiquidAI/d1-Omni-2B-GGUF","gguf":{"architecture":"lfm3"},"pipeline_tag":"any-to-any","tags":["gguf","lfm3","audio-text-to-text"],"siblings":[{"rfilename":"d1-Omni-2B-Q8_0.gguf","size":1846241184}]},
        {"id":"microsoft/Aion-1.0-Instruct-2.3B","pipeline_tag":"text-generation","tags":["safetensors","aion_instruct"],"siblings":[{"rfilename":"model.safetensors","size":4600000000}],"config":{"model_type":"aion_instruct","architectures":["AionInstructForCausalLM"]}},
        {"id":"InfiX-ai/InfiX-V1-base","pipeline_tag":"text-generation","tags":["safetensors","infix_v1"],"siblings":[{"rfilename":"model.safetensors","size":8000000000}],"config":{"model_type":"infix_v1","architectures":["InfixV1ForCausalLM"]}},
        {"id":"Aleph-Alpha/Kolibri-1.1","pipeline_tag":"text-generation","tags":["safetensors","kolibri1_1"],"siblings":[{"rfilename":"model.safetensors","size":8000000000}],"config":{"model_type":"kolibri1_1","architectures":["Kolibri1_1ForCausalLM"]}},
        {"id":"allenai/olmicro-2.7b-base","pipeline_tag":"text-generation","tags":["safetensors","olmicro"],"siblings":[{"rfilename":"model.safetensors","size":5400000000}],"config":{"model_type":"olmicro","architectures":["OlmicroForCausalLM"]}},
        {"id":"sensenova/SenseNova-Loop-9B","pipeline_tag":"image-text-to-text","tags":["safetensors","sensenova_loop","looped-transformer"],"siblings":[{"rfilename":"model.safetensors","size":18000000000}],"config":{"model_type":"sensenova_loop","architectures":["SenseNovaLoopForConditionalGeneration"]}},
        {"id":"ByteDance/Ouro-1.4B","pipeline_tag":"text-generation","tags":["safetensors","ouro","looped-transformer"],"siblings":[{"rfilename":"model.safetensors","size":2800000000}],"config":{"model_type":"ouro","architectures":["OuroForCausalLM"]}},
        {"id":"tomg-group-umd/huginn-0125","pipeline_tag":"text-generation","tags":["safetensors","huginn_raven","looped-transformer"],"siblings":[{"rfilename":"model.safetensors","size":7000000000}],"config":{"model_type":"huginn_raven","architectures":["RavenForCausalLM"]}},
        {"id":"unknown-org/Alien-Arch-9B","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors","size":18000000000}],"config":{"model_type":"totally_unknown_arch","architectures":["TotallyUnknownForCausalLM"]}},
        {"id":"org/Llama-3-8B-EXL2","pipeline_tag":"text-generation","tags":["safetensors","exl2"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}],"config":{"model_type":"llama","architectures":["LlamaForCausalLM"]}},
        {"id":"org/Llama-3-8B-EXL3","pipeline_tag":"text-generation","tags":["safetensors","exl3"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}],"config":{"model_type":"llama","architectures":["LlamaForCausalLM"]}},
        {"id":"org/Llama-3-8B-AQLM","pipeline_tag":"text-generation","tags":["safetensors","aqlm"],"siblings":[{"rfilename":"model.safetensors","size":4000000000}],"config":{"model_type":"llama","architectures":["LlamaForCausalLM"],"quantization_config":{"quant_method":"aqlm"}}},
        {"id":"nvidia/Nemotron-H-Omni-8B","pipeline_tag":"any-to-any","tags":["safetensors","nemotron_h_omni"],"siblings":[{"rfilename":"model.safetensors","size":16000000000}],"config":{"model_type":"nemotron_h_omni","architectures":["NemotronHOmniForConditionalGeneration"]}}
    ]"#;

    let query = HubSearchQuery {
        include_pinned: false,
        compatible_only: false,
        limit: 30,
        ..HubSearchQuery::default()
    };
    let items = parse_hub_models_search_json(payload, &query)?;
    let find = |id: &str| -> Result<&HubModelSummary, String> {
        items
            .iter()
            .find(|m| m.repo_id == id)
            .ok_or_else(|| format!("missing {id}"))
    };

    for &(repo, expected_arch) in &[
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "qwen3_tts"),
        ("sensenova/SenseNova-U1.6-8B-MoT", "neo_chat"),
        ("black-forest-labs/flung-8b", "flung"),
        (
            "salesforce-sovereign-intelligence/SOV-Omni-1-Mini",
            "ultravox",
        ),
        ("baidu/Unlimited-SVG", "deepseek"),
        ("microsoft/Aion-1.0-Instruct-2.3B", "aion"),
        ("InfiX-ai/InfiX-V1-base", "infix"),
        ("Aleph-Alpha/Kolibri-1.1", "kolibri"),
        ("allenai/olmicro-2.7b-base", "olmicro"),
        ("sensenova/SenseNova-Loop-9B", "sensenova_loop"),
        ("ByteDance/Ouro-1.4B", "varloop"),
        ("tomg-group-umd/huginn-0125", "varloop"),
    ] {
        assert_eq!(
            find(repo)?.compatibility,
            FlmCompatibilityVerdict::Supported {
                arch: expected_arch.to_owned(),
            },
            "unexpected verdict for {repo}"
        );
    }

    assert_eq!(
        find("LiquidAI/d1-Omni-2B-GGUF")?.compatibility,
        FlmCompatibilityVerdict::SupportedQuantized {
            arch: "lfm3".to_owned(),
            bits: 8,
        }
    );

    // Unknown arch stays InspectRequired (never falsely Supported).
    assert_eq!(
        find("unknown-org/Alien-Arch-9B")?.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    );

    // Unimplemented quant formats (EXL2, EXL3, AQLM) and Nemotron-H-Omni fail closed as Unsupported.
    for rejected in [
        "org/Llama-3-8B-EXL2",
        "org/Llama-3-8B-EXL3",
        "org/Llama-3-8B-AQLM",
        "nvidia/Nemotron-H-Omni-8B",
    ] {
        assert!(
            matches!(
                find(rejected)?.compatibility,
                FlmCompatibilityVerdict::Unsupported { .. }
            ),
            "quant format {rejected} must be Unsupported, got {:?}",
            find(rejected)?.compatibility
        );
    }

    // Verify all 4 modality flags and JSON serialization on HubModelSummary.
    let tts = find("Qwen/Qwen3-TTS-12Hz-0.6B-Base")?;
    assert!(tts.modalities.supports_audio_out);
    let tts_json = serde_json::to_string(tts)?;
    assert!(
        tts_json.contains("\"supports_audio_out\":true"),
        "{tts_json}"
    );

    let neo = find("sensenova/SenseNova-U1.6-8B-MoT")?;
    assert!(neo.modalities.supports_vision && neo.modalities.supports_image_out);
    let neo_json = serde_json::to_string(neo)?;
    assert!(neo_json.contains("\"supports_vision\":true"), "{neo_json}");
    assert!(
        neo_json.contains("\"supports_image_out\":true"),
        "{neo_json}"
    );

    let sov = find("salesforce-sovereign-intelligence/SOV-Omni-1-Mini")?;
    assert!(sov.modalities.supports_audio);
    let sov_json = serde_json::to_string(sov)?;
    assert!(sov_json.contains("\"supports_audio\":true"), "{sov_json}");

    let svg = find("baidu/Unlimited-SVG")?;
    assert!(svg.modalities.supports_vision);

    let d1 = find("LiquidAI/d1-Omni-2B-GGUF")?;
    assert!(
        d1.modalities.supports_vision
            && d1.modalities.supports_audio
            && d1.modalities.supports_audio_out
    );
    Ok(())
}

#[test]
fn test_l208_config_json_modality_keys_and_enrichment_merge_audio_and_image_out()
-> Result<(), Box<dyn Error>> {
    // Direct config.json key inference for vision_config / audio_encoder_config / talker_config / fm_modules / base_image_seq_len.
    let cfg_audio_enc = r#"{"model_type":"custom_omni","audio_encoder_config":{"hidden_size":768},"vision_config":{"patch_size":16}}"#;
    let caps_omni = ModelModalityCapabilities::from_config_json(cfg_audio_enc, "org/m", "");
    assert!(caps_omni.supports_vision);
    assert!(caps_omni.supports_audio);

    let cfg_talker = r#"{"model_type":"custom_tts","talker_config":{"vocab_size":3072}}"#;
    let caps_tts = ModelModalityCapabilities::from_config_json(cfg_talker, "org/t", "");
    assert!(caps_tts.supports_audio_out);

    let cfg_fm = r#"{"model_type":"custom_mot","fm_modules":{"head":1},"base_image_seq_len":64}"#;
    let caps_img = ModelModalityCapabilities::from_config_json(cfg_fm, "org/i", "");
    assert!(caps_img.supports_image_out);

    // Enrichment must preserve & merge supports_audio_out and supports_image_out into HubModelSummary JSON.
    let mut summary = parse_hub_model_single_json(
        br#"{"id":"custom-org/mystery-speech","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}]}"#,
    )?;
    assert!(!summary.modalities.supports_audio_out);
    enrich_summary_from_config_json(
        &mut summary,
        br#"{"model_type":"qwen3_tts","architectures":["Qwen3TTSForConditionalGeneration"],"talker_config":{"vocab_size":3072}}"#,
    );
    assert!(summary.modalities.supports_audio_out);
    assert_eq!(
        summary.compatibility,
        FlmCompatibilityVerdict::Supported {
            arch: "qwen3_tts".to_owned(),
        }
    );
    let serialized = serde_json::to_string(&summary)?;
    assert!(
        serialized.contains("\"supports_audio_out\":true"),
        "{serialized}"
    );

    let mut img_summary = parse_hub_model_single_json(
        br#"{"id":"custom-org/mystery-mot","pipeline_tag":"text-generation","tags":["safetensors"],"siblings":[{"rfilename":"model.safetensors"}]}"#,
    )?;
    assert!(!img_summary.modalities.supports_image_out);
    enrich_summary_from_config_json(
        &mut img_summary,
        br#"{"model_type":"neo_chat","architectures":["NEOChatModel"],"vision_config":{"patch_size":16},"base_image_seq_len":64}"#,
    );
    assert!(img_summary.modalities.supports_vision);
    assert!(img_summary.modalities.supports_image_out);
    let img_json = serde_json::to_string(&img_summary)?;
    assert!(
        img_json.contains("\"supports_image_out\":true"),
        "{img_json}"
    );
    Ok(())
}
