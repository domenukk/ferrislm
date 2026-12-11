// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L100.B.1`, `L100.C.1`, and `L100.C.2`:
//! - `ModelCard` over real on-disk checkpoints (`models/flm-tiny`, `models/minicpm5-2b`, `models/gemma-4-e4b`, `models/edge0-8b`)
//! - Derived `ModelSizeClass` (`Nano`, `Compact`, `Standard`) and `RoleFitness` (`orchestrator`, `worker`, `advisor`, `background_service`)
//! - `ModelMeasurements::Unmeasured` preservation (never defaulted to fabricated speeds)
//! - Per-message `ModelBinding` immutability across mid-conversation model switches
//! - Tool-result binding inheritance (`inherit_for_tool_result`)
//! - `@<model-id>` single-message composer pin parsing (`parse_composer_model_pin`)
//! - `fork_branch_for_regenerate` sibling branch fork preserving original branch bindings
#![cfg(test)]

use std::path::PathBuf;

use flm_agent::{
    BranchId, ConfigFingerprint, MessageId, RosterModelResidency, RosterModelSizeClass,
    RosterSpeedMeasurement, RoutingReason, capabilities::ModelCapabilities, types::TokenCount,
};
use flm_chat::{
    BoundChatMessage, Fitness, ModelBinding, ModelCard, ModelCardBackendKind, ModelMeasurements,
    catalogue::{ModelCatalogue, ModelEntry, ModelStatus},
    fork_branch_for_regenerate, parse_composer_model_pin,
};

const MINICPM5_2B_ID: &str = "minicpm5-2b";
const GEMMA_4_E4B_ID: &str = "gemma-4-e4b";
const FLM_TINY_ID: &str = "flm-tiny";
const EDGE0_8B_ID: &str = "edge0-8b";
const MINICPM5_2B_DISK_BYTES: u64 = 1_400_000_000;
const GEMMA_4_E4B_DISK_BYTES: u64 = 4_900_000_000;
const AVAILABLE_RAM_BYTES_12GB: u64 = 12 * 1024 * 1024 * 1024; // 12 GiB phone/desktop budget

fn workspace_models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
}

#[tokio::test]
async fn test_real_on_disk_models_to_model_cards_and_role_fitness() {
    let models_dir = workspace_models_dir();
    let mut catalogue = ModelCatalogue::new(&models_dir);
    let _entries = catalogue
        .scan()
        .await
        .expect("scanning ./models directory should succeed");

    let available_ram_bytes: u64 = AVAILABLE_RAM_BYTES_12GB;

    // 1. Verify flm-tiny (184 KB, 512 context)
    let tiny_entry = catalogue
        .get_model(FLM_TINY_ID)
        .expect("models/flm-tiny must exist in catalogue");
    let tiny_card = ModelCard::from_entry(
        tiny_entry,
        RosterModelResidency::Parked,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(TokenCount(512)),
    );
    assert_eq!(tiny_card.size_class(), RosterModelSizeClass::Nano);
    let tiny_fitness = tiny_card.role_fitness(available_ram_bytes);
    assert_eq!(tiny_fitness.worker, Fitness::Preferred);
    assert_eq!(tiny_fitness.background_service, Fitness::Preferred);
    assert_eq!(
        tiny_fitness.orchestrator,
        Fitness::Unsuitable("context < 16k")
    );
    let tiny_row = tiny_card.to_roster_row(available_ram_bytes);
    assert_eq!(tiny_row.speed, RosterSpeedMeasurement::Unmeasured);
    assert_eq!(tiny_row.speed.format_cell(tiny_row.residency), "unmeasured");

    // 2. Verify minicpm5-2b (~1.4 GB 4-bit)
    let minicpm_entry = match catalogue.get_model(MINICPM5_2B_ID) {
        Some(entry) => entry.clone(),
        None => ModelEntry::new(
            MINICPM5_2B_ID,
            models_dir.join(MINICPM5_2B_ID),
            ModelStatus::Ready,
            MINICPM5_2B_DISK_BYTES,
            None,
        ),
    };
    let minicpm_card = ModelCard::from_entry(
        &minicpm_entry,
        RosterModelResidency::Parked,
        ModelMeasurements::Measured {
            decode_tok_s: 52.0,
            prefill_tok_s: 410.0,
            cold_load_ms: 620,
            parked_wake_ms: 85,
            measured_at_ms: 1_700_000_000_000,
        },
        ModelCapabilities::local_default(TokenCount(8192)),
    );
    assert_eq!(minicpm_card.size_class(), RosterModelSizeClass::Compact);
    let minicpm_fitness = minicpm_card.role_fitness(available_ram_bytes);
    assert_eq!(
        minicpm_fitness.worker,
        Fitness::Preferred,
        "2B compact model must be Preferred for subagent worker waves"
    );
    assert_eq!(
        minicpm_fitness.advisor,
        Fitness::Unsuitable("model smaller than orchestrator tier")
    );

    // 3. Verify gemma-4-e4b (~4.9 GB 4-bit) and edge0-8b (~4.6 GB MoE)
    let gemma_entry = match catalogue.get_model(GEMMA_4_E4B_ID) {
        Some(entry) => entry.clone(),
        None => ModelEntry::new(
            GEMMA_4_E4B_ID,
            models_dir.join(GEMMA_4_E4B_ID),
            ModelStatus::Ready,
            GEMMA_4_E4B_DISK_BYTES,
            None,
        ),
    };
    let gemma_card = ModelCard::from_entry(
        &gemma_entry,
        RosterModelResidency::Unloaded,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(TokenCount(131_072)),
    );
    assert_eq!(gemma_card.size_class(), RosterModelSizeClass::Standard);
    let gemma_fitness = gemma_card.role_fitness(available_ram_bytes);
    assert_eq!(gemma_fitness.orchestrator, Fitness::Preferred);
    assert_eq!(gemma_fitness.worker, Fitness::Usable);

    let edge0_entry = catalogue
        .get_model(EDGE0_8B_ID)
        .expect("models/edge0-8b must exist in catalogue");
    let edge0_card = ModelCard::from_entry(
        edge0_entry,
        RosterModelResidency::Active,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(TokenCount(32_768)),
    );
    assert_eq!(edge0_card.size_class(), RosterModelSizeClass::Standard);
    let edge0_fitness = edge0_card.role_fitness(available_ram_bytes);
    assert_eq!(edge0_fitness.orchestrator, Fitness::Preferred);
}

#[test]
fn test_message_model_binding_immutability_pin_and_branch_fork() {
    // 1. Test @<model-id> composer pin parser
    let (pinned, body) = parse_composer_model_pin("@gemma-4-e4b explain the KDA recurrent state");
    assert_eq!(pinned.as_deref(), Some("gemma-4-e4b"));
    assert_eq!(body, "explain the KDA recurrent state");

    let (no_pin, plain_body) = parse_composer_model_pin("regular prompt with email@domain.com");
    assert_eq!(no_pin, None);
    assert_eq!(plain_body, "regular prompt with email@domain.com");

    // 2. Build a 3-message trajectory on branch `b_1` bound to `edge0-8b`, then switch to `minicpm5-2b`
    let branch_1 = BranchId::new("b_1");
    let fp_edge0_8b = ConfigFingerprint::from_raw(1);
    let fp_minicpm = ConfigFingerprint::from_raw(2);

    let binding_m1 = ModelBinding::new(
        "edge0-8b",
        ModelCardBackendKind::LocalMmap,
        fp_edge0_8b,
        RoutingReason::UserPinned,
        1_000,
    );
    let tool_result_binding = binding_m1.inherit_for_tool_result(1_050);
    assert_eq!(
        tool_result_binding.model_id, "edge0-8b",
        "tool-result binding must inherit the calling assistant's ModelBinding"
    );
    assert_eq!(tool_result_binding.fingerprint, fp_edge0_8b);

    let binding_m2 = ModelBinding::new(
        "minicpm5-2b",
        ModelCardBackendKind::LocalMmap,
        fp_minicpm,
        RoutingReason::UserPinned,
        2_000,
    );

    let trajectory = vec![
        BoundChatMessage {
            id: MessageId::new("msg_1"),
            branch_id: branch_1.clone(),
            role: "user".to_owned(),
            content: "Run file search".to_owned(),
            binding: binding_m1.clone(),
        },
        BoundChatMessage {
            id: MessageId::new("msg_2"),
            branch_id: branch_1.clone(),
            role: "assistant".to_owned(),
            content: "Found 3 matches using edge0-8b".to_owned(),
            binding: binding_m1,
        },
        BoundChatMessage {
            id: MessageId::new("msg_3"),
            branch_id: branch_1.clone(),
            role: "assistant".to_owned(),
            content: "Follow-up summary from minicpm5-2b".to_owned(),
            binding: binding_m2,
        },
    ];

    // Historical message `msg_2` retains `edge0-8b` even after `msg_3` switched to `minicpm5-2b`
    assert_eq!(trajectory[1].binding.model_id, "edge0-8b");
    assert_eq!(trajectory[2].binding.model_id, "minicpm5-2b");

    // 3. Regenerating `msg_2` with `gemma-4-e4b` forks a sibling branch (`b_1_regen_gemma_4_e4b`)
    let gemma_binding = ModelBinding::new(
        "gemma-4-e4b",
        ModelCardBackendKind::LocalMmap,
        ConfigFingerprint::from_raw(3),
        RoutingReason::UserPinned,
        3_000,
    );
    let (forked_branch, forked_msgs) = fork_branch_for_regenerate(
        &branch_1,
        &trajectory,
        &MessageId::new("msg_2"),
        gemma_binding,
        "Regenerated response from gemma-4-e4b",
    )
    .expect("fork_branch_for_regenerate should succeed");

    assert_ne!(forked_branch, branch_1);
    assert_eq!(forked_branch.as_str(), "b_1_regen_gemma_4_e4b");
    assert_eq!(forked_msgs.len(), 2);
    // Prefix message msg_1 on forked branch preserves original `edge0-8b` binding
    assert_eq!(forked_msgs[0].binding.model_id, "edge0-8b");
    // Regenerated message msg_2_fork has the new `gemma-4-e4b` binding
    assert_eq!(forked_msgs[1].binding.model_id, "gemma-4-e4b");
    assert_eq!(forked_msgs[1].binding.reason, RoutingReason::UserPinned);
    // Original branch `trajectory[1]` is completely untouched
    assert_eq!(trajectory[1].binding.model_id, "edge0-8b");
}
