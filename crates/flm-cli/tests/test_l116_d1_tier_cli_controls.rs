// verification-level: V5
//! End-to-end integration tests for `L116.D.1`:
//! Unified Cloud Catalogue Models (`flm models add-remote`), 5-Slot Active Tier Assignment
//! (`flm models set-tier`), Composer / CLI Per-Turn Routing Directive (`--tier`, `--cloud-policy`),
//! and `TurnScheduleTrace` Provenance Badges.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::path::PathBuf;

use flm_cli::cmd::{
    ModelsCliArgs, ModelsSubcommand, parse_cli_turn_routing_directive, run_models_cmd,
};
use flm_common::tiers::{ModelTierSlot, TurnCloudPolicy, TurnRoutingDirective};
use flm_runtime::{SchedulerRuntimeSnapshot, SmartTierScheduler};

fn temp_agent_toml_path(test_slug: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("flm_l116_d1_{test_slug}_{}", std::process::id()));
    let file_path = dir.join("agent.toml");
    if file_path.exists()
        && let Err(e) = std::fs::remove_file(&file_path)
    {
        panic!("failed to clean previous temp agent.toml: {e}");
    }
    file_path
}

#[test]
fn test_l116_d1_cli_add_remote_and_set_tier_enforce_locality_and_single_active_roster() {
    let config_path = temp_agent_toml_path("add_remote_and_set_tier");

    // 1. Add a Mistral cloud model with omitted display_name -> fallback `{host}/{remote_model_id}`
    //    and assign it immediately to `large_cloud`.
    let add_mistral = ModelsCliArgs {
        config: config_path.clone(),
        command: Some(ModelsSubcommand::AddRemote {
            preset: "mistral".to_owned(),
            remote_model_id: "mistral-large-latest".to_owned(),
            endpoint_url: String::new(),
            api_key: Some("env:MISTRAL_API_KEY".to_owned()),
            display_name: None,
            assign_active_tier: Some("large_cloud".to_owned()),
            tags: vec!["coding".to_owned(), "tool_use".to_owned()],
            probe: false,
        }),
    };
    let roster_after_mistral = match run_models_cmd(&add_mistral, true) {
        Ok(r) => r,
        Err(e) => panic!("add-remote mistral failed: {e}"),
    };
    assert_eq!(
        roster_after_mistral.get(ModelTierSlot::LargeCloud),
        Some("mistral/mistral-large-latest")
    );

    // 2. Add a Google Gemini Flash cloud model assigned to `small_cloud`.
    let add_gemini = ModelsCliArgs {
        config: config_path.clone(),
        command: Some(ModelsSubcommand::AddRemote {
            preset: "google".to_owned(),
            remote_model_id: "gemini-2.5-flash".to_owned(),
            endpoint_url: String::new(),
            api_key: Some("env:GEMINI_API_KEY".to_owned()),
            display_name: Some("Gemini 2.5 Flash".to_owned()),
            assign_active_tier: Some("small_cloud".to_owned()),
            tags: vec!["general_chat".to_owned(), "vision_understanding".to_owned()],
            probe: false,
        }),
    };
    let roster_after_gemini = match run_models_cmd(&add_gemini, true) {
        Ok(r) => r,
        Err(e) => panic!("add-remote gemini failed: {e}"),
    };
    assert_eq!(
        roster_after_gemini.get(ModelTierSlot::SmallCloud),
        Some("google/gemini-2.5-flash")
    );

    // 3. Assign local models to `tiny` via `flm models set-tier`.
    let set_tiny = ModelsCliArgs {
        config: config_path.clone(),
        command: Some(ModelsSubcommand::SetTier {
            tier: "tiny".to_owned(),
            model_id: Some("qwen3-0.6b".to_owned()),
        }),
    };
    let roster_after_tiny = match run_models_cmd(&set_tiny, true) {
        Ok(r) => r,
        Err(e) => panic!("set-tier tiny failed: {e}"),
    };
    assert_eq!(
        roster_after_tiny.get(ModelTierSlot::Tiny),
        Some("qwen3-0.6b")
    );

    // 4. Locality invariant: placing a remote cloud model into local `small` tier MUST fail.
    let bad_locality = ModelsCliArgs {
        config: config_path,
        command: Some(ModelsSubcommand::SetTier {
            tier: "small".to_owned(),
            model_id: Some("google/gemini-2.5-flash".to_owned()),
        }),
    };
    assert!(
        run_models_cmd(&bad_locality, true).is_err(),
        "remote model in local `small` tier slot must be rejected"
    );
}

#[test]
fn test_l116_d1_turn_routing_directives_and_schedule_trace_badges() {
    // 1. Verify `--cloud-policy` and `--tier` CLI directive parsing (`Auto`, `DisableCloud`, `ForceCloudWithPreAgent`, `PinTier`, `PinModel`).
    let auto_dir = match parse_cli_turn_routing_directive(None, Some("auto"), None) {
        Ok(d) => d,
        Err(e) => panic!("auto policy failed: {e}"),
    };
    assert_eq!(
        auto_dir,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto
        }
    );

    let disable_cloud_dir =
        match parse_cli_turn_routing_directive(None, Some("disable_cloud"), None) {
            Ok(d) => d,
            Err(e) => panic!("disable_cloud policy failed: {e}"),
        };
    assert_eq!(
        disable_cloud_dir,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::DisableCloud
        }
    );

    let force_cloud_dir =
        match parse_cli_turn_routing_directive(None, Some("force_cloud_with_pre_agent"), None) {
            Ok(d) => d,
            Err(e) => panic!("force_cloud_with_pre_agent policy failed: {e}"),
        };
    assert_eq!(
        force_cloud_dir,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::ForceCloudWithPreAgent
        }
    );

    let pin_tier_dir = match parse_cli_turn_routing_directive(Some("large_cloud"), None, None) {
        Ok(d) => d,
        Err(e) => panic!("pin_tier failed: {e}"),
    };
    assert_eq!(
        pin_tier_dir,
        TurnRoutingDirective::PinTier {
            tier: ModelTierSlot::LargeCloud,
            thinking_override: None,
        }
    );

    // 2. Verify `ForceCloudWithPreAgent` schedules `Tiny` first while masking out `Small` and `Large` local models so higher-tier escalation targets only `[SmallCloud, LargeCloud]`.
    let mut roster = flm_common::tiers::ActiveTierRoster::default();
    if let Err(e) = roster.set_active(ModelTierSlot::Tiny, Some("qwen3-0.6b".to_owned()), false) {
        panic!("set tiny: {e}");
    }
    if let Err(e) = roster.set_active(ModelTierSlot::Small, Some("edge0-8b".to_owned()), false) {
        panic!("set small: {e}");
    }
    if let Err(e) = roster.set_active(
        ModelTierSlot::SmallCloud,
        Some("google/gemini-2.5-flash".to_owned()),
        true,
    ) {
        panic!("set small_cloud: {e}");
    }

    let snapshot = SchedulerRuntimeSnapshot {
        roster,
        smart_scheduler_enabled: true,
        coalesce_in_flight_prefill: true,
        dynamic_free_prefill_upgrade: true,
        active_local_model_id: None,
        in_flight_agent_count: 0,
        in_flight_prefill_tokens: 0,
        prefill_chunk_capacity: 2048,
        is_offline: false,
        ..SchedulerRuntimeSnapshot::default()
    };

    let admission = match SmartTierScheduler::plan_initial_admission(&snapshot, force_cloud_dir, 64)
    {
        Ok(a) => a,
        Err(e) => panic!("admission failed: {e}"),
    };
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(
        admission.available_higher_tiers,
        vec![(
            ModelTierSlot::SmallCloud,
            "google/gemini-2.5-flash".to_owned()
        )]
    );
    let plan = SmartTierScheduler::finalize_execution_plan(&snapshot, &admission, None, 1, 64);
    assert!(
        !plan.trace.routing_summary_badge.is_empty(),
        "TurnScheduleTrace routing_summary_badge must be non-empty"
    );
}
