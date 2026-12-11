// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L100.B.1`:
//! - `ModelCard` over `ModelEntry` with `Unmeasured` as a first-class state
//! - Pure fitness derivation naming disqualifying reasons (`"no tool calling"`, context shortfall, RAM shortfall)
//! - Proves that no code path substitutes a default throughput for `Unmeasured` (renders `"unmeasured"` verbatim)
#![cfg(test)]

use std::path::PathBuf;

use flm_agent::{
    RosterModelResidency, RosterSpeedMeasurement,
    capabilities::{ModelCapabilities, ToolCallingStyle},
};
use flm_chat::{Fitness, ModelCard, ModelMeasurements, RoleFitness, catalogue::ModelCatalogue};
use flm_common::{
    TokenCount,
    model_card::{
        DecodeSpeedMeasurement, ModelCard as CoreModelCard, ModelResidency as CoreResidency,
        WorkerFitness,
    },
};

fn workspace_models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("models")
}

#[tokio::test]
async fn test_freshly_downloaded_model_starts_unmeasured() {
    let models_dir = workspace_models_dir();
    let mut catalogue = ModelCatalogue::new(&models_dir);
    let scanned = catalogue
        .scan()
        .await
        .expect("scanning ./models directory should succeed");
    assert!(
        !scanned.is_empty(),
        "expected scanned models in models directory"
    );

    // 1. Freshly discovered on-disk entry starts with Unmeasured measurements
    let tiny_entry = catalogue
        .get_model("flm-tiny")
        .expect("models/flm-tiny must exist in catalogue");

    let card = ModelCard::from_entry(
        tiny_entry,
        RosterModelResidency::Unloaded,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(flm_agent::TokenCount(512)),
    );

    // Assert measurements are strictly Unmeasured — never fabricated
    assert_eq!(card.measurements, ModelMeasurements::Unmeasured);
    let roster_speed = card.measurements.to_roster_speed();
    assert_eq!(roster_speed, RosterSpeedMeasurement::Unmeasured);

    // 2. Proves no code path substitutes a default throughput for Unmeasured
    let cell_text = roster_speed.format_cell(card.roster_residency());
    assert_eq!(
        cell_text, "unmeasured",
        "Unmeasured speed MUST render 'unmeasured' verbatim, never a fabricated default throughput"
    );
    assert!(
        !cell_text.contains("tok/s"),
        "Unmeasured speed cell must never contain 'tok/s'"
    );
    // Verify unified ModelCard dynamic kv_bytes_per_tok and parameter count from ModelSpec / .safetensors headers
    assert!(
        card.kv_bytes_per_tok() > 0 && card.kv_bytes_per_tok() < 6_912,
        "flm-tiny kv_bytes_per_tok must be computed dynamically from its 2-layer ModelSpec, got {}",
        card.kv_bytes_per_tok()
    );
    assert!(
        card.geometry.params_total > 0,
        "flm-tiny params_total must be computed from .safetensors header / ModelSpec"
    );
}

#[tokio::test]
async fn test_fitness_derivation_names_disqualifying_reasons() {
    let models_dir = workspace_models_dir();
    let mut catalogue = ModelCatalogue::new(&models_dir);
    let scanned = catalogue
        .scan()
        .await
        .expect("scanning ./models directory should succeed");
    assert!(
        !scanned.is_empty(),
        "expected scanned models in models directory"
    );

    let available_ram_bytes: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB

    // Case A: Disqualified due to "no tool calling"
    let mut no_tools_caps = ModelCapabilities::local_default(flm_agent::TokenCount(32_768));
    no_tools_caps.tool_calling = ToolCallingStyle::None;

    let edge0_entry = catalogue
        .get_model("edge0-8b")
        .expect("models/edge0-8b must exist in catalogue");

    let card_no_tools = ModelCard::from_entry(
        edge0_entry,
        RosterModelResidency::Active,
        ModelMeasurements::Unmeasured,
        no_tools_caps,
    );
    let fitness_no_tools: RoleFitness = card_no_tools.role_fitness(available_ram_bytes);
    assert_eq!(
        fitness_no_tools.orchestrator,
        Fitness::Unsuitable("no tool calling"),
        "orchestrator fitness must name 'no tool calling' disqualification"
    );
    assert_eq!(
        fitness_no_tools.worker,
        Fitness::Unsuitable("no tool calling"),
        "worker fitness must name 'no tool calling' disqualification"
    );

    // Case B: Disqualified due to context shortfall ("context < 16k")
    let tiny_entry = catalogue
        .get_model("flm-tiny")
        .expect("models/flm-tiny must exist in catalogue");
    let card_short_ctx = ModelCard::from_entry(
        tiny_entry,
        RosterModelResidency::Parked,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(flm_agent::TokenCount(512)),
    );
    let fitness_short_ctx = card_short_ctx.role_fitness(available_ram_bytes);
    assert_eq!(
        fitness_short_ctx.orchestrator,
        Fitness::Unsuitable("context < 16k"),
        "orchestrator fitness must name context shortfall reason"
    );

    // Case C: Disqualified due to exceeding RAM budget ("exceeds available RAM")
    let tight_ram_bytes: u64 = 500 * 1024 * 1024; // 500 MiB: too small for edge0-8b (~1.2 GiB min)
    let card_ram = ModelCard::from_entry(
        edge0_entry,
        RosterModelResidency::Unloaded,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(flm_agent::TokenCount(32_768)),
    );
    let fitness_ram = card_ram.role_fitness(tight_ram_bytes);
    assert_eq!(
        fitness_ram.orchestrator,
        Fitness::Unsuitable("exceeds available RAM"),
        "fitness must name 'exceeds available RAM' when memory budget is insufficient"
    );
    assert_eq!(
        fitness_ram.worker,
        Fitness::Unsuitable("exceeds available RAM"),
        "worker fitness must name 'exceeds available RAM'"
    );
}

#[test]
fn test_core_model_card_and_unmeasured_speed() {
    let speed = DecodeSpeedMeasurement::Unmeasured;
    assert!(!speed.is_measured());
    assert_eq!(speed.format_cell(CoreResidency::Active), "unmeasured");
    assert_eq!(speed.format_cell(CoreResidency::Parked), "unmeasured");
    assert_eq!(speed.format_cell(CoreResidency::Unloaded), "unmeasured");

    let core_card = CoreModelCard::new(
        "edge0-8b".to_owned(),
        flm_common::model_card::ModelSizeClass::Standard,
        CoreResidency::Active,
        DecodeSpeedMeasurement::Unmeasured,
        TokenCount::new(32_768),
        WorkerFitness::Preferred,
    );
    assert!(!core_card.is_measured());
    assert!(core_card.is_worker_usable());
    assert_eq!(core_card.size_class.as_str(), "standard");
    assert_eq!(core_card.residency.as_str(), "active");
    assert_eq!(core_card.worker_fitness.label(), "preferred");
}

#[test]
fn test_model_size_class_from_params() {
    use flm_chat::catalogue::ModelSizeClass;

    // Nano (< 2B)
    assert_eq!(
        ModelSizeClass::from_params(500_000_000),
        ModelSizeClass::Nano
    );
    assert_eq!(
        ModelSizeClass::from_params(1_999_999_999),
        ModelSizeClass::Nano
    );

    // Compact (2–5B)
    assert_eq!(
        ModelSizeClass::from_params(2_000_000_000),
        ModelSizeClass::Compact
    );
    assert_eq!(
        ModelSizeClass::from_params(4_999_999_999),
        ModelSizeClass::Compact
    );

    // Standard (5–12B)
    assert_eq!(
        ModelSizeClass::from_params(5_000_000_000),
        ModelSizeClass::Standard
    );
    assert_eq!(
        ModelSizeClass::from_params(11_999_999_999),
        ModelSizeClass::Standard
    );

    // Large (12–40B)
    assert_eq!(
        ModelSizeClass::from_params(12_000_000_000),
        ModelSizeClass::Large
    );
    assert_eq!(
        ModelSizeClass::from_params(40_000_000_000),
        ModelSizeClass::Large
    );

    // Flagship (> 40B)
    assert_eq!(
        ModelSizeClass::from_params(40_000_000_001),
        ModelSizeClass::Flagship
    );
    assert_eq!(
        ModelSizeClass::from_params(70_000_000_000),
        ModelSizeClass::Flagship
    );
}

#[test]
fn test_catalogue_derive_role_fitness_and_disqualifying_reasons() {
    use flm_chat::catalogue::{ModelGeometry, ResidencyClass, derive_role_fitness};

    let geometry_standard = ModelGeometry {
        params_total: 8_000_000_000,
        params_active: 8_000_000_000,
        layers: 32,
        max_context: 32_768,
        quantisation: "q4k".to_owned(),
        residency_class: ResidencyClass::Resident,
    };

    // Case 1: No tool calling -> orchestrator and worker disqualified with exact reason string
    let mut no_tools_caps = ModelCapabilities::local_default(flm_agent::TokenCount(32_768));
    no_tools_caps.tool_calling = ToolCallingStyle::None;

    let fitness_no_tools = derive_role_fitness(
        &no_tools_caps,
        &geometry_standard,
        &ModelMeasurements::Unmeasured,
    );
    assert_eq!(
        fitness_no_tools.orchestrator,
        Fitness::Unsuitable("no tool calling")
    );
    assert_eq!(
        fitness_no_tools.worker,
        Fitness::Unsuitable("no tool calling")
    );
    // Summariser and titler do not require tool calling
    assert!(fitness_no_tools.summariser.is_usable());
    assert!(fitness_no_tools.titler.is_usable());

    // Case 2: Short context (< 16k for orchestrator, < 4k for summariser)
    let geometry_short_ctx = ModelGeometry {
        params_total: 8_000_000_000,
        params_active: 8_000_000_000,
        layers: 32,
        max_context: 2_048,
        quantisation: "f16".to_owned(),
        residency_class: ResidencyClass::Resident,
    };
    let with_tools_caps = ModelCapabilities::local_default(flm_agent::TokenCount(2_048));
    let fitness_short_ctx = derive_role_fitness(
        &with_tools_caps,
        &geometry_short_ctx,
        &ModelMeasurements::Unmeasured,
    );
    assert_eq!(
        fitness_short_ctx.orchestrator,
        Fitness::Unsuitable("context too short")
    );
    assert_eq!(
        fitness_short_ctx.summariser,
        Fitness::Unsuitable("context too short")
    );
    // Worker and titler allow short context
    assert!(fitness_short_ctx.worker.is_usable());
    assert!(fitness_short_ctx.titler.is_usable());
}

#[test]
fn test_catalogue_unmeasured_first_class_state_no_fabricated_throughput() {
    use flm_chat::catalogue::{ModelGeometry, ResidencyClass};

    let measurements = ModelMeasurements::Unmeasured;
    assert!(!measurements.is_measured());
    assert!(measurements.decode_tokens_per_s().is_none());
    assert!(measurements.prefill_tokens_per_s().is_none());
    assert_eq!(measurements.format_speed_cell(), "unmeasured");

    let card = ModelCard::new(
        "edge0-8b".to_owned(),
        Some("edge0/edge0-8b".to_owned()),
        ModelGeometry {
            params_total: 8_000_000_000,
            params_active: 8_000_000_000,
            layers: 32,
            max_context: 32_768,
            quantisation: "q4k".to_owned(),
            residency_class: ResidencyClass::Resident,
        },
        ModelCapabilities::local_default(flm_agent::TokenCount(32_768)),
        ModelMeasurements::Unmeasured,
        flm_common::model_card::ModelResidency::Active,
    );
    assert_eq!(card.measurements, ModelMeasurements::Unmeasured);
    assert_eq!(card.measurements.format_speed_cell(), "unmeasured");
}

#[tokio::test]
async fn test_model_entry_to_model_card_and_from_config_json() {
    let models_dir = workspace_models_dir();
    let mut catalogue = ModelCatalogue::new(&models_dir);
    let scanned = catalogue
        .scan()
        .await
        .expect("scanning ./models directory should succeed");
    assert_ne!(scanned.len(), 0);

    let entry = catalogue
        .get_model("edge0-8b")
        .expect("models/edge0-8b must exist");

    let card = entry.to_model_card();
    assert_eq!(card.id, "edge0-8b");
    assert_eq!(card.measurements, ModelMeasurements::Unmeasured);
    assert_eq!(
        card.residency,
        flm_chat::catalogue::ModelResidency::Unloaded
    );

    // Test from_config_json
    let sample_config = r#"{
        "max_position_embeddings": 8192,
        "num_hidden_layers": 24,
        "num_parameters": 3000000000,
        "num_local_experts": 8,
        "num_experts_per_tok": 2
    }"#;

    let parsed_card = ModelCard::from_config_json("moe-3b", sample_config)
        .expect("parsing config.json should succeed");
    assert_eq!(parsed_card.id, "moe-3b");
    assert_eq!(parsed_card.geometry.layers, 24);
    assert_eq!(parsed_card.geometry.max_context, 8192);
    assert_eq!(parsed_card.geometry.params_total, 3_000_000_000);
    assert_eq!(
        parsed_card.geometry.residency_class,
        flm_chat::catalogue::ResidencyClass::Streaming
    );
    assert_eq!(parsed_card.measurements, ModelMeasurements::Unmeasured);
}
