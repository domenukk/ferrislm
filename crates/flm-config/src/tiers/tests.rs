use super::{
    ActiveTierRoster, ModelSelector, ModelTierSlot, RecommendedThinkingMode, TaskComplexity,
    TriageDecision, TriageParseError, TurnCloudPolicy, TurnRoutingDirective,
    parse_triage_decision_json,
};

#[test]
fn test_active_tier_roster_enforces_single_active_and_locality() {
    let mut r = ActiveTierRoster::default();
    let res = r.set_active(ModelTierSlot::Tiny, Some("qwen3-0.6b".into()), false);
    assert!(res.is_ok());
    let prev = r
        .set_active(ModelTierSlot::Tiny, Some("gemma-3-1b".into()), false)
        .expect("valid");
    assert_eq!(prev.as_deref(), Some("qwen3-0.6b"));
    assert_eq!(r.get(ModelTierSlot::Tiny), Some("gemma-3-1b"));
    let err_local = r.set_active(ModelTierSlot::Small, Some("custom-cloud-fast".into()), true);
    assert!(err_local.is_err());
    let err_cloud = r.set_active(ModelTierSlot::SmallCloud, Some("edge0-8b".into()), false);
    assert!(err_cloud.is_err());
    assert_eq!(
        r.set_active(
            ModelTierSlot::SmallCloud,
            Some("custom-cloud-fast".into()),
            true
        ),
        Ok(None)
    );
}

#[test]
fn test_force_cloud_with_pre_agent_ignores_larger_local_tiers() {
    let higher =
        ModelTierSlot::Tiny.permitted_higher_tiers(TurnCloudPolicy::ForceCloudWithPreAgent, false);
    assert_eq!(
        higher,
        vec![ModelTierSlot::SmallCloud, ModelTierSlot::LargeCloud]
    );
    let local = ModelTierSlot::Tiny.permitted_higher_tiers(TurnCloudPolicy::DisableCloud, false);
    let expected_local = vec![
        ModelTierSlot::Small,
        ModelTierSlot::Medium,
        ModelTierSlot::Large,
        ModelTierSlot::XLarge,
    ];
    assert_eq!(local, expected_local);
    let offline = ModelTierSlot::Tiny.permitted_higher_tiers(TurnCloudPolicy::Auto, true);
    assert_eq!(offline, expected_local);
}

#[test]
fn test_parse_triage_decision_handles_think_tags_and_validates_tiers() {
    let raw_direct = "<think>Simple arithmetic.</think>\n```json\n{\"action\":\"direct_reply\",\"complexity\":\"trivial\",\"reason\":\"2+2 is trivial\",\"response\":\"4\"}\n```";
    let allowed = vec![ModelTierSlot::Small, ModelTierSlot::LargeCloud];
    let parsed = parse_triage_decision_json(raw_direct, &allowed).expect("valid direct_reply");
    assert_eq!(
        parsed,
        TriageDecision::DirectReply {
            complexity: TaskComplexity::Trivial,
            reason: "2+2 is trivial".to_owned(),
            response: "4".to_owned(),
        }
    );

    let raw_route = "{\"action\":\"route_to_tier\",\"complexity\":\"high\",\"target_tier\":\"large_cloud\",\"thinking_mode\":\"deep\",\"reason\":\"complex multi-file architecture\"}";
    let parsed_route = parse_triage_decision_json(raw_route, &allowed).expect("valid route");
    assert_eq!(
        parsed_route.recommended_thinking_mode(),
        RecommendedThinkingMode::Deep
    );

    let raw_disallowed = "{\"action\":\"route_to_tier\",\"target_tier\":\"small_cloud\"}";
    assert!(matches!(
        parse_triage_decision_json(raw_disallowed, &allowed),
        Err(TriageParseError::DisallowedTargetTier {
            requested: ModelTierSlot::SmallCloud,
            ..
        })
    ));
}

#[test]
fn test_turn_cloud_policy_parses_every_alias_and_rejects_unknown() {
    let cases: &[(&str, TurnCloudPolicy)] = &[
        ("", TurnCloudPolicy::Auto),
        ("auto", TurnCloudPolicy::Auto),
        ("AUTO", TurnCloudPolicy::Auto),
        ("local", TurnCloudPolicy::DisableCloud),
        ("local_only", TurnCloudPolicy::DisableCloud),
        ("disable-cloud", TurnCloudPolicy::DisableCloud),
        ("no_cloud", TurnCloudPolicy::DisableCloud),
        ("cloud", TurnCloudPolicy::ForceCloudWithPreAgent),
        ("force_cloud", TurnCloudPolicy::ForceCloudWithPreAgent),
        (
            "force-cloud-with-pre-agent",
            TurnCloudPolicy::ForceCloudWithPreAgent,
        ),
        ("cloud_with_tiny", TurnCloudPolicy::ForceCloudWithPreAgent),
        ("cloud_direct", TurnCloudPolicy::ForceCloudDirect),
        ("force_cloud_direct", TurnCloudPolicy::ForceCloudDirect),
    ];
    for (raw, want) in cases {
        assert_eq!(raw.parse::<TurnCloudPolicy>().as_ref(), Ok(want), "{raw:?}");
    }
    for policy in [
        TurnCloudPolicy::Auto,
        TurnCloudPolicy::DisableCloud,
        TurnCloudPolicy::ForceCloudWithPreAgent,
        TurnCloudPolicy::ForceCloudDirect,
    ] {
        assert_eq!(policy.as_str().parse::<TurnCloudPolicy>(), Ok(policy));
    }
    let err = "turbo"
        .parse::<TurnCloudPolicy>()
        .expect_err("unknown policy");
    assert!(err.contains("turbo"), "{err}");
}

#[test]
fn test_model_selector_grammar() {
    let ok: &[(&str, ModelSelector)] = &[
        ("auto", ModelSelector::Auto(TurnCloudPolicy::Auto)),
        (" Auto ", ModelSelector::Auto(TurnCloudPolicy::Auto)),
        (
            "auto:local",
            ModelSelector::Auto(TurnCloudPolicy::DisableCloud),
        ),
        (
            "AUTO:Cloud",
            ModelSelector::Auto(TurnCloudPolicy::ForceCloudWithPreAgent),
        ),
        (
            "auto:cloud_direct",
            ModelSelector::Auto(TurnCloudPolicy::ForceCloudDirect),
        ),
        ("tier:auto", ModelSelector::Auto(TurnCloudPolicy::Auto)),
        ("tier:large", ModelSelector::Tier(ModelTierSlot::Large)),
        (
            "tier:small-cloud",
            ModelSelector::Tier(ModelTierSlot::SmallCloud),
        ),
        (
            "Qwen3.5-9B-MLX-4bit",
            ModelSelector::Model("Qwen3.5-9B-MLX-4bit".to_owned()),
        ),
        (
            "cloud:custom-cloud-fast",
            ModelSelector::Model("cloud:custom-cloud-fast".to_owned()),
        ),
        (
            "autopilot-7b",
            ModelSelector::Model("autopilot-7b".to_owned()),
        ),
    ];
    for (raw, want) in ok {
        assert_eq!(ModelSelector::parse(raw).as_ref(), Ok(want), "{raw:?}");
    }
    for bad in ["", "   ", "auto:turbo", "tier:huge"] {
        assert!(
            ModelSelector::parse(bad).is_err(),
            "{bad:?} must be rejected"
        );
    }
}

#[test]
fn test_model_selector_display_round_trips_and_maps_to_directive() {
    let selectors = [
        ModelSelector::Auto(TurnCloudPolicy::Auto),
        ModelSelector::Auto(TurnCloudPolicy::DisableCloud),
        ModelSelector::Auto(TurnCloudPolicy::ForceCloudWithPreAgent),
        ModelSelector::Auto(TurnCloudPolicy::ForceCloudDirect),
        ModelSelector::Tier(ModelTierSlot::XLarge),
        ModelSelector::Model("edge0-8b".to_owned()),
    ];
    for sel in &selectors {
        assert_eq!(
            ModelSelector::parse(&sel.to_string()).as_ref(),
            Ok(sel),
            "{sel}"
        );
    }
    assert_eq!(selectors[1].to_string(), "auto:local");
    assert!(selectors[0].is_routed() && selectors[4].is_routed());
    assert!(!selectors[5].is_routed());
    assert_eq!(
        selectors[1].to_directive(),
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::DisableCloud
        }
    );
    assert_eq!(
        selectors[4].to_directive(),
        TurnRoutingDirective::PinTier {
            tier: ModelTierSlot::XLarge,
            thinking_override: None
        }
    );
    assert_eq!(
        selectors[5].to_directive(),
        TurnRoutingDirective::PinModel {
            model_id: "edge0-8b".to_owned(),
            thinking_override: None
        }
    );
}
