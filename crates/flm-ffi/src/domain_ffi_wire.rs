//! Strongly-typed JSON wire response envelopes for `domain_ffi` dispatchers (`L168.A.2`).

use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct CatalogueInspectWireResponse<'a> {
    pub repo_id: &'a str,
    pub compatibility_kind: &'static str,
    pub compatibility_badge: String,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum TurnRoutingDirectiveWire<'a> {
    PinModel { model_id: &'a str },
    PinTier { tier: &'a str },
    SmartSchedule { cloud_policy: &'a str },
}

#[derive(Serialize)]
pub(crate) struct OsSystemModelEnabledWireResponse {
    pub ok: bool,
    pub enabled: bool,
}

#[derive(Serialize)]
pub(crate) struct RecommendedModelsWireResponse<M> {
    pub models: Vec<M>,
}

#[derive(Serialize)]
pub(crate) struct DeletedModelWireResponse {
    pub deleted: bool,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(crate) enum WireCapacityResponse {
    Known { value: u32 },
    Unavailable { reason: String },
}

#[derive(Serialize)]
pub(crate) struct SystemTelemetryWireResponse {
    pub total_memory_bytes: u64,
    pub available_memory_bytes: u64,
    pub available_ram_mib: u64,
    pub available_vram_mib: u64,
    pub cpu_model: String,
    pub cpu_cores: u32,
    pub gpu_or_npu_name: String,
    pub vulkan_available: bool,
    pub recommended_model_preset: String,
    pub hardware_tier: String,
}

#[derive(Serialize)]
pub(crate) struct CountTokensWireResponse {
    pub tokens: u32,
}

#[derive(Serialize)]
pub(crate) struct WireZoneUsageResponse {
    pub zone: &'static str,
    pub tokens: u32,
    pub cached_in_zone0: bool,
}

#[derive(Serialize)]
pub(crate) struct ContextLedgerWireResponse {
    pub capacity: WireCapacityResponse,
    pub zones: Vec<WireZoneUsageResponse>,
    pub used: u32,
}

#[derive(Serialize)]
pub(crate) struct ContextHudLabelWireResponse {
    pub label: String,
}
