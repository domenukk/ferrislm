// verification-level: V5
#![forbid(unsafe_code)]
//! `L85.C.5`: Verifies `flm_chat::plan_mode::CapabilitySet::READ_ONLY` includes `read_observation`
//! (`TOOL_NAME_READ_OBSERVATION`) so `/plan` mode (`SessionExecutionMode::PlanReadOnly`) allows
//! recalling truncated tool observations while still rejecting all mutating tools.
#![cfg(test)]

use flm_agent::TOOL_NAME_READ_OBSERVATION;
use flm_chat::plan_mode::{CapabilitySet, SessionExecutionMode, enforce_plan_mode_gate};

#[test]
fn test_plan_mode_capability_set_allows_read_observation_and_blocks_mutations() {
    assert!(
        CapabilitySet::READ_ONLY.allows(TOOL_NAME_READ_OBSERVATION),
        "CapabilitySet::READ_ONLY must allow read_observation in /plan mode"
    );
    assert!(
        CapabilitySet::READ_ONLY.allows("file_read"),
        "CapabilitySet::READ_ONLY must allow file_read"
    );
    assert!(
        !CapabilitySet::READ_ONLY.allows("file_write"),
        "CapabilitySet::READ_ONLY must reject mutating file_write"
    );
    assert!(
        !CapabilitySet::READ_ONLY.allows("edit_file"),
        "CapabilitySet::READ_ONLY must reject mutating edit_file"
    );

    enforce_plan_mode_gate(
        SessionExecutionMode::PlanReadOnly,
        TOOL_NAME_READ_OBSERVATION,
    )
    .expect("enforce_plan_mode_gate must permit read_observation in PlanReadOnly mode");

    let err = enforce_plan_mode_gate(SessionExecutionMode::PlanReadOnly, "file_write")
        .expect_err("enforce_plan_mode_gate must reject file_write in PlanReadOnly mode");
    assert!(
        err.to_string().contains("file_write") || err.to_string().contains("PlanReadOnly"),
        "Error must explain PlanReadOnly tool gate rejection, got: {err}"
    );
}
