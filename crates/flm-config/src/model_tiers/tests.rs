use super::*;

#[test]
fn test_remote_model_entry_display_name_and_inference() {
    let empty_err =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::Google, "   ", None, None);
    assert!(
        empty_err.is_err(),
        "from_preset must fail loudly when remote_model_id is omitted"
    );

    let mistral = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Mistral,
        "custom-mistral-model",
        Some("env:MISTRAL_API_KEY".to_owned()),
        None,
    )
    .expect("explicit model slug must construct entry");
    assert_eq!(mistral.resolved_id(), "mistral/custom-mistral-model");
    assert_eq!(
        mistral.resolved_display_name(),
        "api.mistral.ai/custom-mistral-model"
    );
    assert_eq!(mistral.resolved_context_window(), 128_000);
    assert!(!mistral.resolved_supports_vision());
    assert!(mistral.candidate_tiers.contains(&ModelTierSlot::LargeCloud));

    assert_eq!(mistral.cost_per_m_input_usd, None);
    assert_eq!(mistral.cost_per_m_output_usd, None);

    let mut tiers = ModelTiersConfig::default();
    let id = tiers
        .upsert_remote_model(mistral, Some(ModelTierSlot::LargeCloud))
        .expect("upsert remote model");
    assert_eq!(
        tiers.active.get(ModelTierSlot::LargeCloud),
        Some(id.as_str())
    );
    assert!(tiers.validate().is_ok());

    let v1_json = r#"{
        "data": [{
            "id": "custom-probed-model",
            "max_context_length": 262144,
            "capabilities": { "vision": true, "audio": true, "function_calling": true },
            "pricing": { "prompt": "0.000002", "completion": "0.000006" }
        }]
    }"#;
    let probed = parse_v1_models_entry_metadata(
        CloudProviderPreset::Mistral,
        "custom-probed-model",
        v1_json,
    )
    .expect("parse v1/models metadata");
    assert_eq!(probed.context_window, 262_144);
    assert!(probed.supports_vision());
    assert!(probed.supports_audio());
    assert!((probed.cost_per_m_input_usd - 2.0).abs() < 1e-4);
    assert!((probed.cost_per_m_output_usd - 6.0).abs() < 1e-4);

    let probed_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Mistral,
        "custom-probed-model",
        None,
        None,
    )
    .expect("probed entry with explicit model id");
    assert_eq!(probed_entry.context_window, Some(262_144));
    assert_eq!(probed_entry.cost_per_m_input_usd, Some(2.0));
    assert_eq!(probed_entry.cost_per_m_output_usd, Some(6.0));
}

#[test]
fn test_upsert_remote_model_deduplicates_duplicate_canonical_ids() {
    let mut first = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        None,
        Some("Stale First".to_owned()),
    )
    .expect("first entry");
    first.context_window = Some(100_000);

    let mut second_omitted_id = first.clone();
    second_omitted_id.id = String::new();
    second_omitted_id.display_name = Some("Stale Second".to_owned());
    second_omitted_id.context_window = Some(150_000);

    let sibling =
        RemoteModelEntryConfig::from_preset(CloudProviderPreset::OpenAi, "gpt-4.1", None, None)
            .expect("sibling entry");

    let mut tiers = ModelTiersConfig {
        remote_models: vec![first, sibling, second_omitted_id],
        ..ModelTiersConfig::default()
    };

    let mut updated = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-sonnet-4-5",
        None,
        Some("Fresh Canonical".to_owned()),
    )
    .expect("updated entry");
    updated.context_window = Some(200_000);

    let resolved = tiers
        .upsert_remote_model(updated, Some(ModelTierSlot::LargeCloud))
        .expect("upsert deduplicates");
    assert_eq!(resolved, "anthropic/claude-sonnet-4-5");
    assert_eq!(tiers.remote_models.len(), 2);
    assert_eq!(
        tiers.remote_models[0].display_name.as_deref(),
        Some("Fresh Canonical")
    );
    assert_eq!(tiers.remote_models[0].context_window, Some(200_000));
    assert_eq!(tiers.remote_models[1].resolved_id(), "openai/gpt-4.1");
}

#[test]
fn cloud_prefix_handled_in_find_validate_tag_and_remove() {
    let entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::OpenAi,
        "gpt-4.1-mini",
        None,
        None,
    )
    .expect("valid remote entry");
    let mut tiers = ModelTiersConfig {
        remote_models: vec![entry],
        ..ModelTiersConfig::default()
    };
    tiers.active.small_cloud = Some("openai/gpt-4.1-mini".to_owned());

    assert_eq!(
        strip_cloud_model_prefix("cloud:openai/gpt-4.1-mini"),
        "openai/gpt-4.1-mini"
    );
    assert_eq!(
        strip_cloud_model_prefix("  CLOUD:  gpt-4.1-mini  "),
        "gpt-4.1-mini"
    );
    assert_eq!(strip_cloud_model_prefix("cloud:   "), "");
    assert!(
        tiers
            .find_remote_model("cloud:openai/gpt-4.1-mini")
            .is_some()
    );
    assert!(tiers.find_remote_model("CLOUD:gpt-4.1-mini").is_some());
    assert!(tiers.find_remote_model("cloud:").is_none());
    assert!(tiers.find_remote_model("cloud:   ").is_none());

    tiers
        .set_model_size_tier_tag("cloud:openai/gpt-4.1-mini", ModelTierSlot::LargeCloud)
        .expect("tagging cloud:-prefixed remote model succeeds");
    assert!(
        tiers.remote_models[0]
            .candidate_tiers
            .contains(&ModelTierSlot::LargeCloud)
    );

    let mut invalid = tiers.clone();
    invalid.active.small = Some("cloud:openai/gpt-4.1-mini".to_owned());
    assert!(
        invalid.validate().is_err(),
        "cloud:-prefixed remote id must be rejected in local tier slot"
    );

    assert!(!tiers.remove_remote_model("cloud:   "));
    assert!(tiers.remove_remote_model("CLOUD:openai/gpt-4.1-mini"));
    assert_eq!(tiers.remote_models.len(), 0);
    assert!(tiers.active.small_cloud.is_none());
}
