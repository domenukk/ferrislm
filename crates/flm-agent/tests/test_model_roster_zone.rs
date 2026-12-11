// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L100.B.2`:
//! - `<model_roster>` zone injection gating:
//!   - 0 tokens without `spawn_subagent`
//!   - 0 tokens when single usable model exists
//!   - <= 8 rows otherwise (caps at 8 best worker-fitness rows)
//!   - Unmeasured cards print "unmeasured" verbatim
//! - `list_models` tool exposes same values at `Permission::Pure`
#![cfg(test)]

use std::collections::BTreeMap;

use flm_agent::{
    ListModelsTool, MAX_MODEL_ROSTER_ROWS, ModelRosterRow, Permission, RosterModelResidency,
    RosterModelSizeClass, RosterSpeedMeasurement, RosterWorkerFitness, TOOL_NAME_LIST_MODELS,
    prompt_zones::render_model_roster_zone_for_tools, render_model_roster_zone, tool::Tool,
};

#[test]
fn test_model_roster_zone_gating_and_honest_rendering() {
    let sample_rows = vec![
        ModelRosterRow {
            id: "edge0-8b".to_owned(),
            size_class: RosterModelSizeClass::Standard,
            residency: RosterModelResidency::Active,
            worker_fitness: RosterWorkerFitness::Preferred,
            speed: RosterSpeedMeasurement::Measured {
                decode_tok_s: 34.0,
                swap_ms: 120,
            },
            context_window: "128k".to_owned(),
        },
        ModelRosterRow {
            id: "gemma-4-e4b".to_owned(),
            size_class: RosterModelSizeClass::Compact,
            residency: RosterModelResidency::Parked,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Measured {
                decode_tok_s: 21.0,
                swap_ms: 85,
            },
            context_window: "128k".to_owned(),
        },
        ModelRosterRow {
            id: "edge0-35b".to_owned(),
            size_class: RosterModelSizeClass::Large,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "262k".to_owned(),
        },
        ModelRosterRow {
            id: "embedding-encoder-tiny".to_owned(),
            size_class: RosterModelSizeClass::Nano,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Unsuitable("no tool calling".to_owned()),
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "512".to_owned(),
        },
    ];

    // 1. Proves 0 tokens without spawn_subagent
    let without_spawn = render_model_roster_zone(&sample_rows, false);
    assert_eq!(
        without_spawn, "",
        "Roster MUST produce 0 tokens when spawn_subagent is false"
    );

    // 2. Proves 0 tokens with a single usable model
    let single_usable = render_model_roster_zone(&sample_rows[..1], true);
    assert_eq!(
        single_usable, "",
        "Roster MUST produce 0 tokens when only 1 usable model exists"
    );

    // 3. Rendered when >= 2 models are usable and spawn_subagent is true
    let rendered = render_model_roster_zone(&sample_rows, true);
    assert!(rendered.contains("<model_roster>"));
    assert!(rendered.contains("</model_roster>"));
    assert!(rendered.contains("Active model runs with zero swap cost."));
    assert!(rendered.contains("| id | class | state | tok/s | ctx | worker |"));

    // 4. Proves an Unmeasured card renders "unmeasured" verbatim rather than a guessed number
    assert!(
        rendered.contains("unmeasured"),
        "Unmeasured model MUST render verbatim 'unmeasured'"
    );
    assert!(
        !rendered.contains("embedding-encoder-tiny"),
        "Unsuitable models must be excluded from the prompt roster"
    );

    // 5. Test prompt_zones helper with BTreeMap<ToolName, ToolSpec>
    let mut tools = BTreeMap::new();
    let no_spawn_tools = render_model_roster_zone_for_tools(&sample_rows, &tools);
    assert_eq!(no_spawn_tools, "");

    tools.insert(
        flm_agent::types::ToolName::new("spawn_subagent"),
        flm_agent::tool::ToolSpec::new(
            flm_agent::types::ToolName::new("spawn_subagent"),
            "Delegate tasks",
            serde_json::json!({}),
        ),
    );
    let with_spawn_tools = render_model_roster_zone_for_tools(&sample_rows, &tools);
    assert!(with_spawn_tools.contains("<model_roster>"));
}

#[test]
fn test_model_roster_zone_cap_at_8_best_worker_fitness() {
    // Generate 12 usable models: 4 Preferred, 8 Usable
    let mut rows = Vec::new();
    for i in 0..4 {
        rows.push(ModelRosterRow {
            id: format!("preferred-{i}"),
            size_class: RosterModelSizeClass::Compact,
            residency: RosterModelResidency::Parked,
            worker_fitness: RosterWorkerFitness::Preferred,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "32k".to_owned(),
        });
    }
    for i in 0..8 {
        rows.push(ModelRosterRow {
            id: format!("usable-{i}"),
            size_class: RosterModelSizeClass::Standard,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "64k".to_owned(),
        });
    }

    let rendered = render_model_roster_zone(&rows, true);
    let row_count = rendered
        .lines()
        .filter(|line| line.starts_with("| preferred-") || line.starts_with("| usable-"))
        .count();

    // Must be capped at MAX_MODEL_ROSTER_ROWS (8)
    assert_eq!(row_count, MAX_MODEL_ROSTER_ROWS);
    // All 4 Preferred models must be included in the 8 selected
    for i in 0..4 {
        assert!(
            rendered.contains(&format!("preferred-{i}")),
            "Best worker fitness (preferred) must be included before lower fitness"
        );
    }
}

#[tokio::test]
async fn test_list_models_tool_pure_permission_and_filtering() {
    let rows = vec![
        ModelRosterRow {
            id: "edge0-8b".to_owned(),
            size_class: RosterModelSizeClass::Standard,
            residency: RosterModelResidency::Active,
            worker_fitness: RosterWorkerFitness::Preferred,
            speed: RosterSpeedMeasurement::Measured {
                decode_tok_s: 34.0,
                swap_ms: 0,
            },
            context_window: "128k".to_owned(),
        },
        ModelRosterRow {
            id: "edge0-35b".to_owned(),
            size_class: RosterModelSizeClass::Large,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "262k".to_owned(),
        },
        ModelRosterRow {
            id: "unsuitable-model".to_owned(),
            size_class: RosterModelSizeClass::Nano,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Unsuitable("context too short".to_owned()),
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "256".to_owned(),
        },
    ];

    let tool = ListModelsTool::from_rows(rows);
    assert_eq!(tool.name().as_str(), TOOL_NAME_LIST_MODELS);
    assert_eq!(tool.permission(), Permission::Pure);

    // Default filters out unsuitable models
    let res = tool
        .execute(&serde_json::json!({}))
        .await
        .expect("list_models execution should succeed");
    assert_eq!(res["count"], 2);

    // Include unsuitable models flag
    let all_res = tool
        .execute(&serde_json::json!({ "include_unsuitable": true }))
        .await
        .expect("list_models with unsuitable should succeed");
    assert_eq!(all_res["count"], 3);

    // Filter by size_class
    let large_res = tool
        .execute(&serde_json::json!({ "size_class": "large" }))
        .await
        .expect("list_models filter large should succeed");
    assert_eq!(large_res["count"], 1);
    assert_eq!(large_res["models"][0]["id"], "edge0-35b");
}
