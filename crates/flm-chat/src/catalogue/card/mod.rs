//! Unified `ModelCard`, geometry, fitness, and measurement descriptors (`L100.B.1`, `L168.A.3`).

use std::{
    collections::BTreeMap,
    fmt,
    path::Path,
    sync::{Mutex, OnceLock},
};

use flm_agent::{
    ModelRosterRow, RosterModelResidency, RosterModelSizeClass, RosterSpeedMeasurement,
    RosterWorkerFitness,
    capabilities::{ModelCapabilities, ToolCallingStyle},
};
use flm_common::{ModelSpec, model_card::ModelResidency};
use serde::{Deserialize, Serialize};

pub use crate::model_card::{
    STREAMED_MOE_MIN_RESIDENT_BYTES, compute_spec_kv_bytes_per_tok, estimate_spec_geometry,
    inspect_safetensors_headers_in_dir, probe_weight_bytes_from_safetensors_dir,
};
use crate::{catalogue::ModelEntry, error::ChatError};

const MOE_FULL_SIZE_HIDDEN_THRESHOLD: usize = 512;
const DEFAULT_FALLBACK_MAX_CONTEXT: usize = 4_096;
const DEFAULT_FALLBACK_LAYERS: usize = 32;
const ORCHESTRATOR_MIN_CONTEXT_TOKENS: usize = 16_384;
const SUMMARISER_MIN_CONTEXT_TOKENS: usize = 4_096;
const BG_RAM_LIMIT_BYTES: u64 = 256 * 1024 * 1024;

const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_MAX_POS: &str = "max_position_embeddings";
const KEY_NUM_LAYERS: &str = "num_hidden_layers";
const KEY_NUM_PARAMS: &str = "num_parameters";
const KEY_NUM_EXPERTS: &str = "num_local_experts";
const KEY_NUM_ROUTED_EXPERTS: &str = "num_experts";
const KEY_NUM_EXPERTS_PER_TOK: &str = "num_experts_per_tok";
const KEY_HIDDEN_SIZE: &str = "hidden_size";
const KEY_INTERMEDIATE_SIZE: &str = "intermediate_size";
const KEY_VOCAB_SIZE: &str = "vocab_size";

/// Backend execution locus for a [`ModelCard`] and [`crate::model_card::ModelBinding`] (`L100.B.1`, `L100.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCardBackendKind {
    /// Local on-device `mmap` / GPU compute execution.
    LocalMmap,
    /// Remote cloud / HTTP API execution (`0 B` local weight RAM).
    RemoteApi,
}

impl ModelCardBackendKind {
    /// Canonical lowercase identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalMmap => "local_mmap",
            Self::RemoteApi => "remote_api",
        }
    }
}

impl fmt::Display for ModelCardBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Model weight residency classification (`L100.B.1`, §7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyClass {
    /// Fully resident weights in host or VRAM memory.
    Resident,
    /// Hybrid residency combining resident trunk and streaming experts.
    Hybrid,
    /// Fully dynamic streaming weights over `IoPool` / `SlotPool`.
    Streaming,
}

/// Static geometry and architectural dimensions of a model (`L100.B.1`, `L168.A.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGeometry {
    /// Total parameter count across all layers and experts.
    pub params_total: u64,
    /// Active parameters evaluated per token (`== params_total` for dense, `< params_total` for MoE).
    pub params_active: u64,
    /// Total number of transformer layers.
    pub layers: usize,
    /// Maximum context length in tokens.
    pub max_context: usize,
    /// Quantization format string (e.g. `"q4k"`).
    pub quantisation: String,
    /// Execution residency tier classification.
    pub residency_class: ResidencyClass,
}

impl ModelGeometry {
    /// Total parameter count accessor.
    #[must_use]
    pub const fn total_params(&self) -> u64 {
        self.params_total
    }

    /// Active parameter count accessor.
    #[must_use]
    pub const fn active_params(&self) -> u64 {
        self.params_active
    }

    /// Maximum context window in tokens as `u32`.
    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        clamp_max_context_to_u32(self.max_context)
    }

    /// Computes KV cache bytes per token directly from [`ModelSpec`] (`L168.A.3`).
    #[must_use]
    pub fn compute_kv_bytes_per_tok(spec: &ModelSpec) -> u32 {
        compute_spec_kv_bytes_per_tok(spec)
    }

    /// Returns KV cache bytes per token for this geometry.
    #[must_use]
    pub fn kv_bytes_per_tok(&self) -> u32 {
        let layers_u32 = u32::try_from(self.layers.max(1)).unwrap_or(32);
        layers_u32.saturating_mul(256)
    }
}

fn clamp_max_context_to_u32(max_context: usize) -> u32 {
    match u32::try_from(max_context) {
        Ok(val) => val,
        Err(overflow) => {
            tracing::debug!(%overflow, max_context, "max_context exceeded u32::MAX; clamping");
            u32::MAX
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct CachedEntryGeometry {
    pub(super) layers: usize,
    pub(super) raw_max_context: usize,
    pub(super) quantisation: String,
    pub(super) residency_class: ResidencyClass,
    pub(super) params_total: u64,
    pub(super) params_active: u64,
}

#[derive(Debug, Clone)]
struct ResolvedGeometryExtras {
    source_path: Option<std::path::PathBuf>,
    source_disk_bytes: u64,
    geometry_probed: bool,
    disk_bytes: u64,
    resident_min_bytes: u64,
    probed_max_context: Option<usize>,
    kv_bytes_per_tok: u32,
    recurrent_state_bytes: u64,
    architecture: Option<String>,
    skeleton_architecture: Option<String>,
    pack_kind: Option<flm_get::CheckpointPackKind>,
    structural_params_probed: bool,
    params_total_structural: Option<u64>,
    full_geometry: Option<CachedEntryGeometry>,
    modality: Option<flm_get::ModelModalityCapabilities>,
}

impl ResolvedGeometryExtras {
    fn matches_entry(&self, entry: &ModelEntry) -> bool {
        self.source_path.as_deref() == Some(entry.path.as_path())
            && self.source_disk_bytes == entry.disk_usage_bytes
    }
}

fn geometry_extras_cache() -> &'static Mutex<BTreeMap<String, ResolvedGeometryExtras>> {
    static CACHE: OnceLock<Mutex<BTreeMap<String, ResolvedGeometryExtras>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn find_matching_cache_key(
    map: &BTreeMap<String, ResolvedGeometryExtras>,
    id: &str,
) -> Option<String> {
    if map.contains_key(id) {
        return Some(id.to_owned());
    }
    map.keys().find(|k| k.eq_ignore_ascii_case(id)).cloned()
}

fn record_geometry_extras(id: &str, mut extras: ResolvedGeometryExtras) {
    let mut guard = geometry_extras_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing_key) = find_matching_cache_key(&guard, id)
        && let Some(existing) = guard.get(&existing_key)
    {
        let same_path = existing.source_path == extras.source_path;
        let same_size = existing.source_disk_bytes == extras.source_disk_bytes;
        let is_modality_stub = same_path && !existing.geometry_probed;
        if (same_path && same_size) || is_modality_stub {
            if extras.modality.is_none() {
                extras.modality = existing.modality;
            }
            if !extras.structural_params_probed && existing.structural_params_probed && same_size {
                extras.structural_params_probed = true;
                extras.params_total_structural = existing.params_total_structural;
            }
            if extras.full_geometry.is_none() && same_size {
                extras.full_geometry.clone_from(&existing.full_geometry);
            }
        }
        if existing_key != id {
            guard.remove(&existing_key);
        }
    }
    guard.insert(id.to_owned(), extras);
}

fn record_structural_params_for_entry(entry: &ModelEntry, params_total: Option<u64>) {
    let mut guard = geometry_extras_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing_key) = find_matching_cache_key(&guard, &entry.id)
        && let Some(existing) = guard.get_mut(&existing_key)
        && existing.matches_entry(entry)
    {
        existing.structural_params_probed = true;
        existing.params_total_structural = params_total;
        return;
    }
    let preserved_modality = find_matching_cache_key(&guard, &entry.id)
        .and_then(|k| guard.get(&k))
        .filter(|e| e.source_path.as_deref() == Some(entry.path.as_path()))
        .and_then(|e| e.modality);
    guard.insert(
        entry.id.clone(),
        ResolvedGeometryExtras {
            source_path: Some(entry.path.clone()),
            source_disk_bytes: entry.disk_usage_bytes,
            geometry_probed: false,
            disk_bytes: entry.disk_usage_bytes,
            resident_min_bytes: entry.disk_usage_bytes,
            probed_max_context: None,
            kv_bytes_per_tok: 0,
            recurrent_state_bytes: 0,
            architecture: None,
            skeleton_architecture: None,
            pack_kind: None,
            structural_params_probed: true,
            params_total_structural: params_total,
            full_geometry: None,
            modality: preserved_modality,
        },
    );
}

fn lookup_raw_geometry_extras(id: &str) -> Option<ResolvedGeometryExtras> {
    let guard = geometry_extras_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(id).cloned().or_else(|| {
        guard
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(id))
            .map(|(_, v)| v.clone())
    })
}

fn lookup_geometry_extras(id: &str) -> Option<ResolvedGeometryExtras> {
    lookup_raw_geometry_extras(id).filter(|e| e.geometry_probed)
}

/// Looks up cached [`flm_get::ModelModalityCapabilities`] for `(id, dir)` without touching disk.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn lookup_cached_modality(
    id: &str,
    dir: &Path,
) -> Option<flm_get::ModelModalityCapabilities> {
    lookup_raw_geometry_extras(id)
        .filter(|e| e.source_path.as_deref() == Some(dir))
        .and_then(|e| e.modality)
}

/// Records resolved [`flm_get::ModelModalityCapabilities`] for `(id, dir)` into the shared
/// geometry cache while preserving any already-probed structural geometry fields.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn record_cached_modality(
    id: &str,
    dir: &Path,
    modality: flm_get::ModelModalityCapabilities,
) {
    let mut guard = geometry_extras_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing_key) = find_matching_cache_key(&guard, id)
        && let Some(existing) = guard.get_mut(&existing_key)
        && existing.source_path.as_deref() == Some(dir)
    {
        existing.modality = Some(modality);
        return;
    }
    guard.insert(
        id.to_owned(),
        ResolvedGeometryExtras {
            source_path: Some(dir.to_path_buf()),
            source_disk_bytes: 0,
            geometry_probed: false,
            disk_bytes: 0,
            resident_min_bytes: 0,
            probed_max_context: None,
            kv_bytes_per_tok: 0,
            recurrent_state_bytes: 0,
            architecture: None,
            skeleton_architecture: None,
            pack_kind: None,
            structural_params_probed: false,
            params_total_structural: None,
            full_geometry: None,
            modality: Some(modality),
        },
    );
}

/// Immediately invalidates cached geometry, parameter counts, and modality flags for `id`.
pub(crate) fn invalidate_geometry_extras(id: &str) {
    let mut guard = geometry_extras_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove(id);
    let case_matches: Vec<String> = guard
        .keys()
        .filter(|k| k.eq_ignore_ascii_case(id))
        .cloned()
        .collect();
    for key in case_matches {
        guard.remove(&key);
    }
}

/// Empirical throughput and latency measurements for a [`ModelCard`] (`L100.B.1`, `L168.A.3`).
///
/// Unbenchmarked models MUST remain [`Self::Unmeasured`] — never populated with hardcoded guesses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum ModelMeasurements {
    /// Model has not been benchmarked on this device yet.
    Unmeasured,
    /// Empirical measurements recorded on this device.
    Measured {
        /// Measured decode throughput in tokens/second.
        decode_tok_s: f32,
        /// Measured prefill throughput in tokens/second.
        prefill_tok_s: f32,
        /// Measured cold load latency in milliseconds.
        cold_load_ms: u32,
        /// Measured parked-to-active wake latency in milliseconds.
        parked_wake_ms: u32,
        /// Timestamp (epoch milliseconds) when measured.
        measured_at_ms: u64,
    },
}

impl ModelMeasurements {
    /// Returns `true` if empirical measurements are present.
    #[must_use]
    pub const fn is_measured(&self) -> bool {
        matches!(self, Self::Measured { .. })
    }

    /// Returns measured decode throughput, or `None` if unmeasured.
    #[must_use]
    pub const fn decode_tokens_per_s(&self) -> Option<f32> {
        match self {
            Self::Unmeasured => None,
            Self::Measured { decode_tok_s, .. } => Some(*decode_tok_s),
        }
    }

    /// Returns measured prefill throughput, or `None` if unmeasured.
    #[must_use]
    pub const fn prefill_tokens_per_s(&self) -> Option<f32> {
        match self {
            Self::Unmeasured => None,
            Self::Measured { prefill_tok_s, .. } => Some(*prefill_tok_s),
        }
    }

    /// Formats throughput as a compact UI display cell string.
    #[must_use]
    pub fn format_speed_cell(&self) -> String {
        match self {
            Self::Unmeasured => "unmeasured".to_owned(),
            Self::Measured { decode_tok_s, .. } => format!("{decode_tok_s:.0}"),
        }
    }

    /// Converts to [`RosterSpeedMeasurement`] for `<model_roster>` rendering.
    #[must_use]
    pub const fn to_roster_speed(&self) -> RosterSpeedMeasurement {
        match self {
            Self::Unmeasured => RosterSpeedMeasurement::Unmeasured,
            Self::Measured {
                decode_tok_s,
                parked_wake_ms,
                ..
            } => RosterSpeedMeasurement::Measured {
                decode_tok_s: *decode_tok_s,
                swap_ms: *parked_wake_ms,
            },
        }
    }
}

/// Model parameter size class categorization (`L100.B.1`, §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSizeClass {
    /// Models with < 2B parameters.
    Nano,
    /// Models with 2B - 5B parameters.
    Compact,
    /// Models with 5B - 12B parameters.
    Standard,
    /// Models with 12B - 40B parameters.
    Large,
    /// Models with > 40B parameters.
    Flagship,
}

impl ModelSizeClass {
    /// Categorizes a parameter count into a [`ModelSizeClass`].
    #[must_use]
    pub const fn from_params(params: u64) -> Self {
        if params < 2_000_000_000 {
            Self::Nano
        } else if params < 5_000_000_000 {
            Self::Compact
        } else if params < 12_000_000_000 {
            Self::Standard
        } else if params <= 40_000_000_000 {
            Self::Large
        } else {
            Self::Flagship
        }
    }

    /// Canonical lowercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Compact => "compact",
            Self::Standard => "standard",
            Self::Large => "large",
            Self::Flagship => "flagship",
        }
    }
}

impl fmt::Display for ModelSizeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Suitability verdict for a model in an agentic role (`L100.B.1`, §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fitness {
    /// Model lacks a required capability or exceeds the role's memory budget.
    Unsuitable(&'static str),
    /// Model meets functional baseline for the role.
    Usable,
    /// Model is in the sweet spot for the role.
    Preferred,
}

impl Fitness {
    /// Returns `true` if the model is usable or preferred.
    #[must_use]
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::Usable | Self::Preferred)
    }

    /// Converts to [`RosterWorkerFitness`].
    #[must_use]
    pub fn to_roster_worker_fitness(self) -> RosterWorkerFitness {
        match self {
            Self::Unsuitable(reason) => RosterWorkerFitness::Unsuitable(reason.to_owned()),
            Self::Usable => RosterWorkerFitness::Usable,
            Self::Preferred => RosterWorkerFitness::Preferred,
        }
    }
}

/// Unified role fitness matrix across agentic roles (`L100.B.1`, `L168.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleFitness {
    /// Suitability as the long-horizon parent orchestrator.
    pub orchestrator: Fitness,
    /// Suitability as a bounded subagent wave worker (`spawn_subagent`).
    pub worker: Fitness,
    /// Suitability as a high-capability `/advisor` checkpoint reviewer.
    pub advisor: Fitness,
    /// Suitability under headless `256 MiB` `RamBudgetClass::BackgroundService`.
    pub background_service: Fitness,
    /// Suitability as context summariser.
    pub summariser: Fitness,
    /// Suitability as conversation titler.
    pub titler: Fitness,
}

/// Derives [`RoleFitness`] as a pure function of capabilities, geometry, and measurements (`L100.B.1`, §7.3).
#[must_use]
pub const fn derive_role_fitness(
    capabilities: &ModelCapabilities,
    geometry: &ModelGeometry,
    measurements: &ModelMeasurements,
) -> RoleFitness {
    let default_disk = geometry.params_total.div_euclid(2);
    let default_resident = match geometry.residency_class {
        ResidencyClass::Streaming | ResidencyClass::Hybrid => {
            if default_disk < STREAMED_MOE_MIN_RESIDENT_BYTES {
                default_disk
            } else {
                STREAMED_MOE_MIN_RESIDENT_BYTES
            }
        }
        ResidencyClass::Resident => default_disk,
    };
    derive_role_fitness_full(
        capabilities,
        geometry,
        measurements,
        default_disk,
        default_resident,
        false,
        None,
    )
}

const fn derive_role_fitness_full(
    capabilities: &ModelCapabilities,
    geometry: &ModelGeometry,
    _measurements: &ModelMeasurements,
    disk_bytes: u64,
    resident_min_bytes: u64,
    is_remote: bool,
    available_ram: Option<u64>,
) -> RoleFitness {
    let has_tools = !matches!(capabilities.tool_calling, ToolCallingStyle::None);
    let fits_ram = match available_ram {
        Some(ram) => is_remote || resident_min_bytes <= ram,
        None => true,
    };
    let size = RosterModelSizeClass::derive(geometry.params_active, disk_bytes, is_remote);

    let orchestrator = if !has_tools {
        Fitness::Unsuitable("no tool calling")
    } else if !fits_ram {
        Fitness::Unsuitable("exceeds available RAM")
    } else if geometry.max_context < ORCHESTRATOR_MIN_CONTEXT_TOKENS {
        match available_ram {
            Some(_) => Fitness::Unsuitable("context < 16k"),
            None => Fitness::Unsuitable("context too short"),
        }
    } else if matches!(
        size,
        RosterModelSizeClass::Standard
            | RosterModelSizeClass::Large
            | RosterModelSizeClass::Flagship
    ) && capabilities.supports_reasoning()
    {
        Fitness::Preferred
    } else {
        Fitness::Usable
    };

    let worker = if !has_tools {
        Fitness::Unsuitable("no tool calling")
    } else if !fits_ram {
        Fitness::Unsuitable("exceeds available RAM")
    } else if matches!(
        size,
        RosterModelSizeClass::Nano | RosterModelSizeClass::Compact
    ) {
        Fitness::Preferred
    } else {
        Fitness::Usable
    };

    let advisor = if !fits_ram {
        Fitness::Unsuitable("exceeds available RAM")
    } else if matches!(
        size,
        RosterModelSizeClass::Large | RosterModelSizeClass::Flagship
    ) && capabilities.supports_reasoning()
    {
        Fitness::Preferred
    } else if matches!(size, RosterModelSizeClass::Standard) {
        Fitness::Usable
    } else {
        Fitness::Unsuitable("model smaller than orchestrator tier")
    };

    let background_service = if is_remote || resident_min_bytes <= BG_RAM_LIMIT_BYTES {
        if has_tools {
            Fitness::Preferred
        } else {
            Fitness::Usable
        }
    } else {
        Fitness::Unsuitable("exceeds 256 MiB background service cap")
    };

    let summariser = if geometry.max_context < SUMMARISER_MIN_CONTEXT_TOKENS {
        Fitness::Unsuitable("context too short")
    } else {
        Fitness::Usable
    };

    RoleFitness {
        orchestrator,
        worker,
        advisor,
        background_service,
        summariser,
        titler: Fitness::Preferred,
    }
}

/// Conversion trait bridging [`ModelResidency`] and [`RosterModelResidency`].
pub trait IntoModelResidency {
    /// Converts `self` into [`ModelResidency`].
    fn into_model_residency(self) -> ModelResidency;
}

impl IntoModelResidency for ModelResidency {
    fn into_model_residency(self) -> ModelResidency {
        self
    }
}

impl IntoModelResidency for RosterModelResidency {
    fn into_model_residency(self) -> ModelResidency {
        match self {
            Self::Active => ModelResidency::Active,
            Self::Parked => ModelResidency::Parked,
            Self::Unloaded => ModelResidency::Unloaded,
            Self::Remote => ModelResidency::Remote,
        }
    }
}

const fn to_roster_residency(residency: ModelResidency) -> RosterModelResidency {
    match residency {
        ModelResidency::Active => RosterModelResidency::Active,
        ModelResidency::Parked => RosterModelResidency::Parked,
        ModelResidency::Unloaded => RosterModelResidency::Unloaded,
        ModelResidency::Remote => RosterModelResidency::Remote,
    }
}

/// Unified catalogue and runtime descriptor for a model (`L100.B.1`, `L168.A.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    /// Canonical model identifier.
    pub id: String,
    /// Optional remote repository source or display label.
    pub source: Option<String>,
    /// Model architectural geometry.
    pub geometry: ModelGeometry,
    /// Agent capability flags and context window.
    pub capabilities: ModelCapabilities,
    /// Empirical throughput measurements (or `Unmeasured`).
    pub measurements: ModelMeasurements,
    /// Live scheduler residency tier.
    pub residency: ModelResidency,
}

impl ModelCard {
    /// Creates a new [`ModelCard`].
    #[must_use]
    pub const fn new(
        id: String,
        source: Option<String>,
        geometry: ModelGeometry,
        capabilities: ModelCapabilities,
        measurements: ModelMeasurements,
        residency: ModelResidency,
    ) -> Self {
        Self {
            id,
            source,
            geometry,
            capabilities,
            measurements,
            residency,
        }
    }

    /// Constructs a [`ModelCard`] from an on-disk [`ModelEntry`], live residency, and empirical measurements (`L168.A.3`).
    #[must_use]
    pub fn from_entry<R: IntoModelResidency>(
        entry: &ModelEntry,
        residency: R,
        measurements: ModelMeasurements,
        capabilities: ModelCapabilities,
    ) -> Self {
        let model_residency = residency.into_model_residency();
        if let Some(extras) = lookup_raw_geometry_extras(&entry.id)
            && extras.matches_entry(entry)
            && let Some(cached) = extras.full_geometry
        {
            let max_context = geometry::cap_bounded_context(&capabilities, cached.raw_max_context);
            let mut effective_caps = capabilities;
            if effective_caps.max_context.0 == 0 {
                effective_caps.max_context =
                    flm_agent::TokenCount(clamp_max_context_to_u32(max_context));
            }
            return Self {
                id: entry.id.clone(),
                source: None,
                geometry: ModelGeometry {
                    params_total: cached.params_total,
                    params_active: cached.params_active,
                    layers: cached.layers,
                    max_context,
                    quantisation: cached.quantisation,
                    residency_class: cached.residency_class,
                },
                capabilities: effective_caps,
                measurements,
                residency: model_residency,
            };
        }

        let disk_bytes = entry.disk_usage_bytes;
        let resolved = geometry::resolve_entry_geometry_fields(entry, &capabilities, disk_bytes);

        record_geometry_extras(
            &entry.id,
            ResolvedGeometryExtras {
                source_path: Some(entry.path.clone()),
                source_disk_bytes: disk_bytes,
                geometry_probed: true,
                disk_bytes: resolved.effective_disk_bytes,
                resident_min_bytes: resolved.resident_min_bytes,
                probed_max_context: resolved.probed_max_context,
                kv_bytes_per_tok: resolved.kv_per_tok,
                recurrent_state_bytes: resolved.recurrent_bytes,
                architecture: resolved.architecture,
                skeleton_architecture: resolved.skeleton_architecture,
                pack_kind: resolved.pack_kind,
                structural_params_probed: true,
                params_total_structural: resolved.structural_params_total,
                full_geometry: Some(CachedEntryGeometry {
                    layers: resolved.layers,
                    raw_max_context: resolved.raw_max_context,
                    quantisation: resolved.quantisation.clone(),
                    residency_class: resolved.residency_class,
                    params_total: resolved.params_total,
                    params_active: resolved.params_active,
                }),
                modality: None,
            },
        );

        let mut effective_caps = capabilities;
        if effective_caps.max_context.0 == 0 {
            effective_caps.max_context =
                flm_agent::TokenCount(clamp_max_context_to_u32(resolved.max_context));
        }

        Self {
            id: entry.id.clone(),
            source: None,
            geometry: ModelGeometry {
                params_total: resolved.params_total,
                params_active: resolved.params_active,
                layers: resolved.layers,
                max_context: resolved.max_context,
                quantisation: resolved.quantisation,
                residency_class: resolved.residency_class,
            },
            capabilities: effective_caps,
            measurements,
            residency: model_residency,
        }
    }

    /// Execution backend kind (`LocalMmap` vs `RemoteApi`).
    #[must_use]
    pub const fn backend_kind(&self) -> ModelCardBackendKind {
        if matches!(self.residency, ModelResidency::Remote) {
            ModelCardBackendKind::RemoteApi
        } else {
            ModelCardBackendKind::LocalMmap
        }
    }

    /// Converts `self.residency` into [`RosterModelResidency`].
    #[must_use]
    pub const fn roster_residency(&self) -> RosterModelResidency {
        to_roster_residency(self.residency)
    }

    /// Returns KV cache cost per context token in bytes computed from [`ModelSpec`].
    #[must_use]
    pub fn kv_bytes_per_tok(&self) -> u32 {
        lookup_geometry_extras(&self.id)
            .map_or_else(|| self.geometry.kv_bytes_per_tok(), |e| e.kv_bytes_per_tok)
    }

    /// Returns on-disk checkpoint footprint in bytes.
    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        lookup_geometry_extras(&self.id).map_or_else(
            || self.geometry.params_total.div_euclid(2),
            |e| e.disk_bytes,
        )
    }

    /// Returns minimum resident RAM required to run a single session in bytes.
    #[must_use]
    pub fn resident_min_bytes(&self) -> u64 {
        if let Some(extras) = lookup_geometry_extras(&self.id) {
            return extras.resident_min_bytes;
        }
        let disk = self.disk_bytes();
        match self.geometry.residency_class {
            ResidencyClass::Streaming | ResidencyClass::Hybrid => {
                disk.min(STREAMED_MOE_MIN_RESIDENT_BYTES)
            }
            ResidencyClass::Resident => disk,
        }
    }

    /// Returns fixed per-session recurrent state bytes (e.g. KDA state + conv history).
    #[must_use]
    pub fn recurrent_state_bytes(&self) -> u64 {
        lookup_geometry_extras(&self.id).map_or(0, |e| e.recurrent_state_bytes)
    }

    /// Returns the structurally detected architecture label (e.g. `"latent sparse MoE (qwen4exp)"`, `"qwen4exp"`).
    #[must_use]
    pub fn architecture(&self) -> Option<String> {
        lookup_geometry_extras(&self.id).and_then(|e| e.architecture)
    }

    /// Returns the skeleton/trunk GGUF `general.architecture` string when present (e.g. `"qwen4exp"`).
    #[must_use]
    pub fn skeleton_architecture(&self) -> Option<String> {
        lookup_geometry_extras(&self.id).and_then(|e| e.skeleton_architecture)
    }

    /// Returns the structural [`flm_get::CheckpointPackKind`] (`SafeTensors`, `Gguf`, `StrataPack`) when probed.
    #[must_use]
    pub fn pack_kind(&self) -> Option<flm_get::CheckpointPackKind> {
        lookup_geometry_extras(&self.id).and_then(|e| e.pack_kind)
    }

    /// Computes the zero-`mmap` structural minimum resident footprint in bytes for `entry` (`L193.A`).
    ///
    /// Returns `Some(floor)` when `entry` is a streamable checkpoint (`MlpKind::Moe` `ModelSpec`,
    /// `StrataPack` `LowRamStream`, or sparse GGUF) and caches `probed_max_context` / `pack_kind`.
    #[must_use]
    pub fn structural_resident_min_bytes(entry: &ModelEntry) -> Option<u64> {
        geometry::resolve_structural_resident_min_bytes_for_entry(entry)
    }

    /// Looks up the structurally probed maximum context length in tokens for `model_id` if known (`L193.A`).
    #[must_use]
    pub fn lookup_probed_max_context(model_id: &str) -> Option<usize> {
        lookup_geometry_extras(model_id.trim())
            .and_then(|e| e.probed_max_context)
            .filter(|&c| c > 0)
    }

    /// Extracts the structurally probed total parameter count for `entry` when available (`L193.A`).
    #[must_use]
    pub fn structural_total_params(entry: &ModelEntry) -> Option<u64> {
        if let Some(extras) = lookup_raw_geometry_extras(&entry.id)
            && extras.matches_entry(entry)
            && extras.structural_params_probed
        {
            return extras.params_total_structural;
        }
        let probed = geometry::probe_structural_total_params_for_entry(entry);
        record_structural_params_for_entry(entry, probed);
        probed
    }

    /// Derives the [`RosterModelSizeClass`] from `geometry` and on-disk footprint (`L100.B.1`).
    #[must_use]
    pub fn size_class(&self) -> RosterModelSizeClass {
        RosterModelSizeClass::derive(
            self.geometry.params_active,
            self.disk_bytes(),
            matches!(self.backend_kind(), ModelCardBackendKind::RemoteApi),
        )
    }

    /// Derives the canonical [`flm_config::ModelTierSlot`] from this card's `geometry.params_total` (`L170.A.3`).
    #[must_use]
    pub const fn candidate_tier_slot(&self) -> flm_config::ModelTierSlot {
        flm_get::ModelSizeBucket::from_param_count(self.geometry.params_total).to_tier_slot()
    }

    /// Resolves the canonical [`flm_config::ModelTierSlot`] for an installed local model from its
    /// [`ModelEntry`], identifier, and on-disk footprint (`L170.A.3`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn resolve_local_candidate_tier(
        id: &str,
        disk_bytes: u64,
        entry: Option<&ModelEntry>,
    ) -> flm_config::ModelTierSlot {
        let probed_weight_bytes =
            match crate::models::try_probed_weight_bytes_for_alias(id).as_ref() {
                Some(&val) => val,
                None => 0,
            };
        let header_total_params = entry.and_then(Self::structural_total_params);
        flm_get::ModelSizeBucket::resolve_for_local_model(
            id,
            disk_bytes,
            probed_weight_bytes,
            header_total_params,
        )
        .to_tier_slot()
    }

    /// Derives the [`RoleFitness`] matrix for this card without a specific RAM ceiling.
    #[must_use]
    pub const fn derive_role_fitness(&self) -> RoleFitness {
        derive_role_fitness(&self.capabilities, &self.geometry, &self.measurements)
    }

    /// Computes [`RoleFitness`] considering `available_ram_bytes` (`L100.B.1`).
    #[must_use]
    pub fn role_fitness(&self, available_ram_bytes: u64) -> RoleFitness {
        let is_remote = matches!(self.backend_kind(), ModelCardBackendKind::RemoteApi);
        derive_role_fitness_full(
            &self.capabilities,
            &self.geometry,
            &self.measurements,
            self.disk_bytes(),
            self.resident_min_bytes(),
            is_remote,
            Some(available_ram_bytes),
        )
    }

    /// Converts this [`ModelCard`] into a compact [`ModelRosterRow`] for `<model_roster>` and `list_models`.
    #[must_use]
    pub fn to_roster_row(&self, available_ram_bytes: u64) -> ModelRosterRow {
        let fitness = self.role_fitness(available_ram_bytes);
        let ctx = self.geometry.max_context_tokens();
        let ctx_str = if ctx >= 1024 && ctx.is_multiple_of(1024) {
            format!("{}k", ctx.div_euclid(1024))
        } else {
            ctx.to_string()
        };
        ModelRosterRow {
            id: self.id.clone(),
            size_class: self.size_class(),
            residency: to_roster_residency(self.residency),
            worker_fitness: fitness.worker.to_roster_worker_fitness(),
            speed: self.measurements.to_roster_speed(),
            context_window: ctx_str,
        }
    }

    /// Parses a [`ModelCard`] from model id and raw `config.json` contents (`L168.A.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::Serialization`] if JSON parsing fails.
    pub fn from_config_json(id: &str, json_str: &str) -> Result<Self, ChatError> {
        Self::from_config_json_and_dir(id, json_str, None)
    }

    /// Parses a [`ModelCard`] from `config.json` and optional model directory containing `.safetensors` shards (`L168.A.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::Serialization`] if JSON parsing fails.
    pub fn from_config_json_and_dir(
        id: &str,
        json_str: &str,
        model_dir: Option<&Path>,
    ) -> Result<Self, ChatError> {
        let value: serde_json::Value =
            serde_json::from_str(json_str).map_err(|err| ChatError::Serialization {
                details: format!("invalid JSON: {err}"),
            })?;
        let resolved_spec = geometry::resolve_spec_from_json_value(id, &value);
        let header_stats =
            model_dir.and_then(|d| inspect_safetensors_headers_in_dir(d, resolved_spec.as_ref()));

        let probed_max_context = resolved_spec
            .as_ref()
            .map(ModelSpec::max_position_embeddings)
            .or_else(|| geometry::json_usize_either(&value, KEY_MAX_POS))
            .filter(|&c| c > 0);
        let max_context = geometry::fallback_max_context_or(probed_max_context);
        let layers = resolved_spec
            .as_ref()
            .map(|s| s.layers.len().max(s.dims.num_hidden_layers))
            .or_else(|| geometry::json_usize_either(&value, KEY_NUM_LAYERS))
            .unwrap_or(DEFAULT_FALLBACK_LAYERS);
        let is_moe = resolved_spec.as_ref().map_or_else(
            || {
                geometry::json_usize_either(&value, KEY_NUM_EXPERTS)
                    .or_else(|| geometry::json_usize_either(&value, KEY_NUM_ROUTED_EXPERTS))
                    .is_some_and(|n| n > 0)
            },
            |s| !s.is_dense(),
        );

        let (params_total, params_active, disk_bytes) = geometry::resolve_config_json_params(
            &value,
            resolved_spec.as_ref(),
            header_stats,
            layers,
            is_moe,
        );

        let quantisation = resolved_spec.as_ref().map_or_else(
            || DEFAULT_QUANT_CODE.to_owned(),
            |s| format_quant_scheme_code(&s.quant),
        );
        let residency_class = if is_moe {
            ResidencyClass::Streaming
        } else {
            ResidencyClass::Resident
        };
        let kv_per_tok = resolved_spec.as_ref().map_or_else(
            || u32::try_from(layers).unwrap_or(32).saturating_mul(256),
            compute_spec_kv_bytes_per_tok,
        );
        let recurrent_bytes = resolved_spec
            .as_ref()
            .map_or(0, |s| s.recurrent_state_bytes() as u64);
        let resident_min =
            geometry::compute_resident_min_bytes(resolved_spec.as_ref(), is_moe, disk_bytes);

        record_geometry_extras(
            id,
            ResolvedGeometryExtras {
                source_path: model_dir.map(Path::to_path_buf),
                source_disk_bytes: disk_bytes,
                geometry_probed: true,
                disk_bytes,
                resident_min_bytes: resident_min,
                probed_max_context,
                kv_bytes_per_tok: kv_per_tok,
                recurrent_state_bytes: recurrent_bytes,
                architecture: value
                    .get("model_type")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                skeleton_architecture: None,
                pack_kind: Some(flm_get::CheckpointPackKind::SafeTensors),
                structural_params_probed: header_stats.is_some(),
                params_total_structural: header_stats
                    .and_then(|(h_tot, _, _)| (h_tot > 0).then_some(h_tot)),
                full_geometry: Some(CachedEntryGeometry {
                    layers,
                    raw_max_context: max_context,
                    quantisation: quantisation.clone(),
                    residency_class,
                    params_total,
                    params_active,
                }),
                modality: None,
            },
        );

        let max_ctx_u32 = clamp_max_context_to_u32(max_context);
        Ok(Self {
            id: id.to_owned(),
            source: None,
            geometry: ModelGeometry {
                params_total,
                params_active,
                layers,
                max_context,
                quantisation,
                residency_class,
            },
            capabilities: ModelCapabilities::local_default(flm_agent::TokenCount(max_ctx_u32)),
            measurements: ModelMeasurements::Unmeasured,
            residency: ModelResidency::Unloaded,
        })
    }
}

mod geometry;
pub(crate) use geometry::{DEFAULT_QUANT_CODE, format_quant_scheme_code};
