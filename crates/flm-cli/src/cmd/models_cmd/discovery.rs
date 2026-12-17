//! Local model store discovery and `flm models list` / `list-tiers` rendering (`L116.D.1`, `L140.D.1`).

#![forbid(unsafe_code)]

use std::{collections::BTreeSet, path::PathBuf};

use flm_common::tiers::{ActiveTierRoster, ModelTierSlot, ModelUseCaseTag};
use flm_config::RemoteModelEntryConfig;
use serde::{Deserialize, Serialize};

/// Display label for an OS system model whose status is failed/unavailable.
const OS_MODEL_UNAVAILABLE_STATUS_LABEL: &str = "unavailable";
const STATUS_READY: &str = "ready";
const ARCH_UNKNOWN: &str = "unknown";
const EXT_SAFETENSORS: &str = "safetensors";
const EXT_GGUF: &str = "gguf";
const PARENT_DIR_SEGMENT: &str = "..";

#[derive(Debug, Serialize)]
struct OsSystemModelListEntryJson {
    id: String,
    display_name: String,
    runtime_family: &'static str,
    provider_label: &'static str,
    app_ram_overhead_bytes: u64,
    weight_bytes: u64,
    size_tag: &'static str,
    status: &'static str,
    candidate_tiers: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SuggestedModelListEntryJson {
    alias: &'static str,
    repo: &'static str,
    runtime_family: &'static str,
    weight_bytes: u64,
    size_tag: &'static str,
    candidate_tiers: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ModelsListReportJson<'a> {
    count: usize,
    os_system_models: Vec<OsSystemModelListEntryJson>,
    local_models: &'a [InstalledLocalModel],
    models: Vec<SuggestedModelListEntryJson>,
    active_tiers: &'a ActiveTierRoster,
    remote_models: &'a [RemoteModelEntryConfig],
}

#[derive(Debug, Serialize)]
struct ModelsListTiersReportJson<'a> {
    os_system_models: &'a [flm_config::OsSystemModelEntryConfig],
    local_models: &'a [InstalledLocalModel],
    active_tiers: &'a ActiveTierRoster,
    remote_models: &'a [RemoteModelEntryConfig],
    special_use_case_active: &'a std::collections::BTreeMap<ModelUseCaseTag, String>,
}

fn print_models_list_human(
    cfg: &flm_config::FlmConfig,
    os_entries: &[flm_config::OsSystemModelEntryConfig],
    os_registry: &flm_chat::SharedOsSystemRuntimeRegistry,
    local_models: &[InstalledLocalModel],
) {
    if !os_entries.is_empty() {
        crate::out_println!(
            "On-Device OS System Models ({} NPU/ANE Built-In · 0 MB App RAM):",
            os_entries.len()
        );
        for os_entry in os_entries {
            let status = os_registry.status_for(os_entry.preset);
            let cat_status = status.to_catalogue_status();
            let status_label = if cat_status == flm_chat::ModelStatus::Failed {
                OS_MODEL_UNAVAILABLE_STATUS_LABEL
            } else {
                cat_status.as_str()
            };
            crate::out_println!(
                "  {:<30} {:<38} {:<12} {}",
                os_entry.resolved_id(),
                os_entry.resolved_display_name(),
                status_label,
                flm_config::OS_SYSTEM_MODEL_SIZE_TAG
            );
        }
        crate::out_println!("");
    }
    if !local_models.is_empty() {
        crate::out_println!("Installed Local Models ({}):", local_models.len());
        for m in local_models {
            crate::out_println!(
                "  {:<28} {:<24} {:>11}   [{}]   {}",
                m.name,
                m.arch,
                m.format_size(),
                m.status,
                m.path
            );
        }
        crate::out_println!("");
    }
    if !cfg.model_tiers.remote_models.is_empty() {
        crate::out_println!(
            "Registered Cloud / Remote Models ({}):",
            cfg.model_tiers.remote_models.len()
        );
        for rm in &cfg.model_tiers.remote_models {
            crate::out_println!(
                "  {:<30} {:<48} ctx={}   {}",
                rm.resolved_id(),
                rm.resolved_display_name(),
                rm.context_window.unwrap_or(128_000),
                rm.resolved_endpoint_url()
            );
        }
        crate::out_println!("");
    }
    crate::out_println!(
        "Suggested Catalogue Models ({}):",
        flm_chat::models::KNOWN_HUB_ALIASES.len()
    );
    crate::out_println!(
        "{:<18} {:<44} {:<14} {:<16} Scale",
        "Alias",
        "Repository",
        "Size",
        "Tier"
    );
    crate::out_println!("{:-<130}", "");
    for known in flm_chat::models::KNOWN_HUB_ALIASES {
        let weight_bytes = flm_chat::models::effective_weight_bytes_for_alias(known.alias);
        let size_display = format_catalogue_weight_size(weight_bytes);
        let size_tag = flm_chat::models::weight_size_tag_for_model(known.alias, weight_bytes);
        let candidate_slot = derive_candidate_tier_for_alias(known.alias, weight_bytes);
        crate::out_println!(
            "{:<18} {:<44} {:<14} {:<16} {}",
            known.alias,
            known.repo,
            size_display,
            candidate_slot.display_name(),
            size_tag
        );
    }
}

pub(super) fn handle_models_list(cfg: &flm_config::FlmConfig, json_output: bool) {
    let local_models = discover_installed_local_models();
    let os_registry = flm_chat::global_os_system_runtime_registry();
    let os_entries = cfg.model_tiers.effective_os_system_models();
    let mut os_system_models = Vec::with_capacity(os_entries.len());
    for os_entry in &os_entries {
        let status = os_registry.status_for(os_entry.preset);
        let cand: Vec<String> = os_entry
            .candidate_tiers
            .iter()
            .map(|s| s.display_name().to_owned())
            .collect();
        os_system_models.push(OsSystemModelListEntryJson {
            id: os_entry.resolved_id(),
            display_name: os_entry.resolved_display_name(),
            runtime_family: flm_config::ModelRuntimeFamily::OsSystem.as_str(),
            provider_label: os_entry.preset.provider_label(),
            app_ram_overhead_bytes: 0,
            weight_bytes: 0,
            size_tag: flm_config::OS_SYSTEM_MODEL_SIZE_TAG,
            status: status.to_catalogue_status().as_str(),
            candidate_tiers: cand,
        });
    }

    let mut suggested_models = Vec::with_capacity(flm_chat::models::KNOWN_HUB_ALIASES.len());
    for known in flm_chat::models::KNOWN_HUB_ALIASES {
        let weight_bytes = flm_chat::models::effective_weight_bytes_for_alias(known.alias);
        let size_tag = flm_chat::models::weight_size_tag_for_model(known.alias, weight_bytes);
        let candidate_slot = derive_candidate_tier_for_alias(known.alias, weight_bytes);
        let mut candidate_tiers = vec![candidate_slot.display_name().to_owned()];
        for active_slot in cfg.model_tiers.active.active_slots_for_model(known.alias) {
            let display = active_slot.display_name().to_owned();
            if !candidate_tiers.contains(&display) {
                candidate_tiers.push(display);
            }
        }
        suggested_models.push(SuggestedModelListEntryJson {
            alias: known.alias,
            repo: known.repo,
            runtime_family: flm_config::ModelRuntimeFamily::LocalWeights.as_str(),
            weight_bytes,
            size_tag,
            candidate_tiers,
        });
    }
    if json_output {
        crate::out_json!(&ModelsListReportJson {
            count: suggested_models.len(),
            os_system_models,
            local_models: &local_models,
            models: suggested_models,
            active_tiers: &cfg.model_tiers.active,
            remote_models: &cfg.model_tiers.remote_models,
        });
    } else {
        print_models_list_human(cfg, &os_entries, os_registry, &local_models);
    }
}

pub(super) fn handle_models_list_tiers(cfg: &flm_config::FlmConfig, json_output: bool) {
    const UNASSIGNED_LABEL: &str = "<unassigned>";
    const AUTO_SUFFIX: &str = " (auto)";
    let local_models = discover_installed_local_models();
    let os_entries = cfg.model_tiers.effective_os_system_models();
    let (effective_roster, _tier_paths) = resolve_effective_local_tier_roster(&cfg.model_tiers);
    if json_output {
        crate::out_json!(&ModelsListTiersReportJson {
            os_system_models: &os_entries,
            local_models: &local_models,
            active_tiers: &effective_roster,
            remote_models: &cfg.model_tiers.remote_models,
            special_use_case_active: &cfg.model_tiers.special_use_case_active,
        });
    } else {
        let os_registry = flm_chat::global_os_system_runtime_registry();
        let ready_os_entries: Vec<_> = os_entries
            .iter()
            .filter(|os_entry| os_registry.status_for(os_entry.preset).is_ready())
            .collect();
        if !ready_os_entries.is_empty() {
            crate::out_println!("On-Device OS System Models ({}):", ready_os_entries.len());
            for os_entry in ready_os_entries {
                crate::out_println!(
                    "  {:28} {:36} 0 MB RAM   {}",
                    os_entry.resolved_id(),
                    os_entry.resolved_display_name(),
                    os_entry.preset.provider_label()
                );
            }
            crate::out_println!("");
        }
        crate::out_println!("Installed Local Models ({}):", local_models.len());
        if local_models.is_empty() {
            crate::out_println!("  (none found in ./models)");
        } else {
            for m in &local_models {
                crate::out_println!(
                    "  {:28} {:24} {:>11}   [{}]   {}",
                    m.name,
                    m.arch,
                    m.format_size(),
                    m.status,
                    m.path
                );
            }
        }
        if !cfg.model_tiers.remote_models.is_empty() {
            crate::out_println!(
                "\nRegistered Cloud / Remote Models ({}):",
                cfg.model_tiers.remote_models.len()
            );
            for rm in &cfg.model_tiers.remote_models {
                crate::out_println!(
                    "  {:28} {:48} ctx={}   {}",
                    rm.resolved_id(),
                    rm.resolved_display_name(),
                    rm.context_window.unwrap_or(128_000),
                    rm.resolved_endpoint_url()
                );
            }
        }
        crate::out_println!("\nActive Tier Assignments:");
        for slot in ModelTierSlot::ALL {
            let slot_tag = format!("({})", slot.as_str());
            let assignment_display = if let Some(explicit) = cfg.model_tiers.active.get(slot) {
                explicit.to_owned()
            } else if let Some(auto_assigned) = effective_roster.get(slot) {
                format!("{auto_assigned}{AUTO_SUFFIX}")
            } else {
                UNASSIGNED_LABEL.to_owned()
            };
            crate::out_println!(
                "  {:<15} {:<14} : {:<30}  ({})",
                slot.display_name(),
                slot_tag,
                assignment_display,
                slot.best_for()
            );
        }
    }
}

/// Discovered installed local model checkpoint (`L140.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledLocalModel {
    /// Directory or model identifier name.
    pub name: String,
    /// Model architecture or weight format family.
    pub arch: String,
    /// Total weight footprint in megabytes.
    pub size_mb: u64,
    /// Total weight footprint in bytes.
    #[serde(default)]
    pub size_bytes: u64,
    /// Filesystem path to the model directory or weight file.
    pub path: String,
    /// Model readiness status (`"ready"` or `"import required"`).
    pub status: String,
}

impl InstalledLocalModel {
    /// Formats the local model footprint, showing `KB` when `< 1 MB` and `MB` otherwise.
    #[must_use]
    pub fn format_size(&self) -> String {
        format_local_model_disk_usage(self.size_bytes, self.size_mb)
    }

    /// Returns true if this checkpoint requires import before it can run (`L140.D.1`).
    #[must_use]
    pub fn is_import_required(&self) -> bool {
        self.status == flm_config::os_models::GGUF_IMPORT_REQUIRED_STATUS
    }

    /// Returns true if this checkpoint is fully runnable native local weights.
    #[must_use]
    pub fn is_runnable(&self) -> bool {
        self.status == STATUS_READY
    }
}

/// Formats local model disk usage (`bytes`), displaying `KB` when `0 < bytes < 1 MiB` instead of `0 MB`.
#[must_use]
pub fn format_local_model_disk_usage(bytes: u64, size_mb: u64) -> String {
    if bytes > 0 && bytes < 1024 * 1024 {
        format!("{} KB", bytes.div_ceil(1024))
    } else if bytes >= 1024 * 1024 {
        format!("{} MB", bytes.div_euclid(1024 * 1024))
    } else {
        format!("{size_mb} MB")
    }
}

/// Resolves the effective [`flm_common::tiers::ActiveTierRoster`] and `model_id -> path` table by
/// auto-populating unconfigured local slots from runnable installed checkpoints.
#[must_use]
pub fn resolve_effective_local_tier_roster(
    tiers_cfg: &flm_config::ModelTiersConfig,
) -> (
    ActiveTierRoster,
    std::collections::BTreeMap<String, PathBuf>,
) {
    const MIN_REAL_AUTO_TIER_BYTES: u64 = 16 * flm_common::MIB;
    const FILE_MODEL_SPEC_JSON: &str = "model_spec.json";

    let discovered = discover_installed_local_models();
    let mut path_map = std::collections::BTreeMap::new();
    let has_full_sized = discovered
        .iter()
        .any(|m| m.is_runnable() && m.size_bytes >= MIN_REAL_AUTO_TIER_BYTES);
    let mut entries = Vec::with_capacity(discovered.len());
    for item in &discovered {
        if !item.is_runnable() {
            continue;
        }
        let path = PathBuf::from(&item.path);
        path_map.insert(item.name.clone(), path.clone());
        if has_full_sized && item.size_bytes < MIN_REAL_AUTO_TIER_BYTES {
            continue;
        }
        let spec_path = path.join(FILE_MODEL_SPEC_JSON);
        let parsed_spec = match std::fs::read_to_string(&spec_path) {
            Ok(raw) => match serde_json::from_str::<flm_common::spec::ModelSpec>(&raw) {
                Ok(spec) => Some(spec),
                Err(err) => {
                    tracing::debug!(path = %spec_path.display(), error = %err, "ignoring invalid model_spec.json");
                    None
                }
            },
            Err(err) => {
                tracing::trace!(path = %spec_path.display(), error = %err, "no model_spec.json in checkpoint");
                None
            }
        };
        entries.push(flm_chat::catalogue::ModelEntry::new(
            item.name.clone(),
            path,
            flm_chat::ModelStatus::Ready,
            item.size_bytes,
            parsed_spec,
        ));
    }
    let mut roster = tiers_cfg.active.clone();
    if !entries.is_empty() {
        let load_budget = flm_common::model_fitness::load_budget_bytes(0);
        flm_chat::tier_router::auto_populate_local_tier_slots(
            tiers_cfg,
            &mut roster,
            &entries,
            load_budget,
        );
    }
    (roster, path_map)
}

struct CanonicalModelTarget {
    canonical_path: PathBuf,
    is_alias: bool,
}

struct SeenTargetSlot {
    index: usize,
    was_alias: bool,
}

struct DiscoveredFileCandidate {
    item: InstalledLocalModel,
    target: CanonicalModelTarget,
}

struct PendingDirCandidate {
    path: PathBuf,
    name: String,
    canonical_path: PathBuf,
    is_alias: bool,
}

struct DirWeightsSummary {
    total_bytes: u64,
    has_safetensors: bool,
    has_gguf: bool,
}

fn resolve_canonical_model_target(path: &std::path::Path) -> Option<CanonicalModelTarget> {
    let mut is_alias = match path.symlink_metadata() {
        Ok(m) => m.file_type().is_symlink(),
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "symlink_metadata unavailable");
            false
        }
    };
    let mut target = path.to_path_buf();
    if path.is_dir() {
        let alias_marker = path.join(crate::backend::model_dir_resolver::FILE_ALIAS_MARKER);
        if alias_marker.is_file() {
            is_alias = true;
            let raw = match std::fs::read_to_string(&alias_marker) {
                Ok(s) => s,
                Err(err) => {
                    tracing::debug!(path = %alias_marker.display(), error = %err, "Failed reading .flm_alias");
                    return None;
                }
            };
            let rel = raw.trim();
            if rel.is_empty() || rel.contains(PARENT_DIR_SEGMENT) {
                return None;
            }
            let resolved = path.parent().map(|p| p.join(rel))?;
            if !resolved.exists() {
                return None;
            }
            target = resolved;
        }
    }
    let canon = match std::fs::canonicalize(&target) {
        Ok(c) => c,
        Err(err) => {
            tracing::trace!(path = %target.display(), error = %err, "canonicalize fallback");
            target
        }
    };
    let matches_canon_name = match (
        path.file_name().and_then(|s| s.to_str()),
        canon.file_name().and_then(|s| s.to_str()),
    ) {
        (Some(entry_name), Some(canon_name)) => entry_name.eq_ignore_ascii_case(canon_name),
        _ => true,
    };
    if !matches_canon_name {
        is_alias = true;
    }
    Some(CanonicalModelTarget {
        canonical_path: canon,
        is_alias,
    })
}

fn probe_runnable_gguf_arch_and_status(path: &std::path::Path) -> Option<String> {
    let gguf_path = crate::backend::gguf::resolve_gguf_entry(path)?;
    match crate::backend::fit_planner::resolve_primary_gguf_model_spec(&gguf_path, None) {
        Ok(spec) => Some(spec.arch.as_str().to_owned()),
        Err(err) => {
            tracing::debug!(path = %gguf_path.display(), error = %err, "GGUF checkpoint requires import or lacks runnable metadata");
            None
        }
    }
}

/// Discovers installed local model directories and checkpoints in the models store (`L140.D.1`).
#[must_use]
pub fn discover_installed_local_models() -> Vec<InstalledLocalModel> {
    let mut candidate_dirs = Vec::new();
    if let Some(env_dir) = std::env::var_os("FLM_MODELS_DIR").filter(|v| !v.is_empty()) {
        candidate_dirs.push(PathBuf::from(env_dir));
        if flm_config::store::cli_store_dir_override().is_some() {
            candidate_dirs
                .push(crate::cmd::state_cmd::resolve_shared_store_dir(None).join("models"));
        }
    } else {
        candidate_dirs.push(PathBuf::from("models"));
        candidate_dirs.push(crate::cmd::state_cmd::resolve_shared_store_dir(None).join("models"));
        candidate_dirs.extend(crate::backend::candidate_model_roots(None));
    }
    let mut seen_dirs = BTreeSet::new();
    let mut seen_names = BTreeSet::new();
    let mut seen_targets: std::collections::BTreeMap<PathBuf, SeenTargetSlot> =
        std::collections::BTreeMap::new();
    let mut out: Vec<InstalledLocalModel> = Vec::new();
    for dir in candidate_dirs {
        let canon = match std::fs::canonicalize(&dir) {
            Ok(resolved) => resolved,
            Err(err) => {
                tracing::debug!(
                    path = %dir.display(),
                    error = %err,
                    "Model root directory does not exist or could not be canonicalized"
                );
                continue;
            }
        };
        if !seen_dirs.insert(canon.clone()) {
            continue;
        }
        for item in discover_installed_local_models_in(&canon) {
            let item_path = PathBuf::from(&item.path);
            let target =
                resolve_canonical_model_target(&item_path).unwrap_or(CanonicalModelTarget {
                    canonical_path: item_path,
                    is_alias: false,
                });
            if let Some(existing) = seen_targets.get(&target.canonical_path) {
                if existing.was_alias
                    && !target.is_alias
                    && !seen_names.contains(&item.name)
                    && let Some(slot) = out.get_mut(existing.index)
                {
                    let idx = existing.index;
                    seen_names.remove(&slot.name);
                    seen_names.insert(item.name.clone());
                    *slot = item;
                    seen_targets.insert(
                        target.canonical_path,
                        SeenTargetSlot {
                            index: idx,
                            was_alias: false,
                        },
                    );
                }
                continue;
            }
            if seen_names.insert(item.name.clone()) {
                let idx = out.len();
                out.push(item);
                seen_targets.insert(
                    target.canonical_path,
                    SeenTargetSlot {
                        index: idx,
                        was_alias: target.is_alias,
                    },
                );
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

#[derive(Deserialize)]
struct ModelConfigTextHeader {
    model_type: Option<String>,
}

#[derive(Deserialize)]
struct ModelConfigArchHeader {
    model_type: Option<String>,
    text_config: Option<ModelConfigTextHeader>,
    #[serde(default)]
    architectures: Vec<String>,
}

fn read_model_arch_from_config(cfg_path: &std::path::Path) -> String {
    if !cfg_path.exists() {
        if cfg_path.parent().is_some_and(|dir| {
            dir.join("tts_b6369a24.safetensors").exists()
                || dir.file_name().and_then(|n| n.to_str()) == Some("pocket-tts")
        }) {
            return "pocket_tts".to_owned();
        }
        return "unknown".to_owned();
    }
    match std::fs::read_to_string(cfg_path) {
        Ok(raw) => serde_json::from_str::<ModelConfigArchHeader>(&raw).map_or_else(
            |parse_err| {
                tracing::debug!(error = %parse_err, "failed parsing config.json");
                "unknown".to_owned()
            },
            |hdr| {
                hdr.model_type
                    .or_else(|| hdr.text_config.and_then(|tc| tc.model_type))
                    .or_else(|| hdr.architectures.into_iter().next())
                    .unwrap_or_else(|| "unknown".to_owned())
            },
        ),
        Err(read_err) => {
            tracing::debug!(error = %read_err, "failed reading config.json");
            "unknown".to_owned()
        }
    }
}

fn scan_model_dir_weights(path: &std::path::Path) -> DirWeightsSummary {
    let mut total_bytes = 0u64;
    let mut has_safetensors = false;
    let mut has_gguf = false;
    match std::fs::read_dir(path) {
        Ok(sub_entries) => {
            for sub_res in sub_entries {
                let sub = match sub_res {
                    Ok(sub) => sub,
                    Err(err) => {
                        tracing::debug!(error = %err, "skipping unreadable model subdirectory entry");
                        continue;
                    }
                };
                let file_name = sub.file_name();
                let Some(n) = file_name.to_str() else {
                    continue;
                };
                let ext = std::path::Path::new(n).extension();
                let is_st = ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_SAFETENSORS));
                let is_gg = ext.is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF));
                if is_st || is_gg {
                    has_safetensors |= is_st;
                    has_gguf |= is_gg;
                    match sub.metadata() {
                        Ok(meta) => total_bytes = total_bytes.saturating_add(meta.len()),
                        Err(meta_err) => {
                            tracing::debug!(error = %meta_err, "failed reading weight metadata");
                        }
                    }
                }
            }
        }
        Err(dir_err) => {
            tracing::debug!(error = %dir_err, "failed reading model subdirectory");
        }
    }
    DirWeightsSummary {
        total_bytes,
        has_safetensors,
        has_gguf,
    }
}

/// Discovers installed local model directories and checkpoints within `models_dir` (`L140.D.1`).
#[must_use]
pub fn discover_installed_local_models_in(
    models_dir: &std::path::Path,
) -> Vec<InstalledLocalModel> {
    let mut file_candidates: Vec<DiscoveredFileCandidate> = Vec::new();
    let mut dir_candidates: Vec<PendingDirCandidate> = Vec::new();
    let entries = match std::fs::read_dir(models_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, path = %models_dir.display(), "models directory not readable");
            return Vec::new();
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                tracing::debug!(error = %err, "skipping unreadable models_dir entry");
                continue;
            }
        };
        let path = entry.path();
        if path.is_file() {
            if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF))
            {
                let file_name_ok = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_none_or(|n| !flm_get::hub::is_mmproj_file(n));
                if !file_name_ok {
                    continue;
                }
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map_or_else(|| "gguf_model".to_owned(), str::to_owned);
                let size_bytes = match entry.metadata() {
                    Ok(m) => m.len(),
                    Err(meta_err) => {
                        tracing::debug!(error = %meta_err, "failed reading standalone gguf metadata");
                        0
                    }
                };
                let (arch, status) = match probe_runnable_gguf_arch_and_status(&path) {
                    Some(resolved_arch) => (resolved_arch, STATUS_READY.to_owned()),
                    None => (
                        EXT_GGUF.to_owned(),
                        flm_config::os_models::GGUF_IMPORT_REQUIRED_STATUS.to_owned(),
                    ),
                };
                let target =
                    resolve_canonical_model_target(&path).unwrap_or_else(|| CanonicalModelTarget {
                        canonical_path: path.clone(),
                        is_alias: false,
                    });
                file_candidates.push(DiscoveredFileCandidate {
                    item: InstalledLocalModel {
                        name,
                        arch,
                        size_mb: size_bytes.div_euclid(1024 * 1024),
                        size_bytes,
                        path: path.display().to_string(),
                        status,
                    },
                    target,
                });
            }
            continue;
        }

        let Some(name) = path.file_name().and_then(|s| s.to_str()).map(str::to_owned) else {
            continue;
        };
        let Some(target) = resolve_canonical_model_target(&path) else {
            continue;
        };
        dir_candidates.push(PendingDirCandidate {
            path,
            name,
            canonical_path: target.canonical_path,
            is_alias: target.is_alias,
        });
    }

    // Deduplicate aliased directories by canonical target BEFORE scanning weights or parsing GGUF
    // headers so symlink/`.flm_alias` entries never double filesystem I/O.
    file_candidates.sort_by(|a, b| {
        a.target
            .is_alias
            .cmp(&b.target.is_alias)
            .then_with(|| a.item.name.cmp(&b.item.name))
    });
    dir_candidates.sort_by(|a, b| {
        a.is_alias
            .cmp(&b.is_alias)
            .then_with(|| a.name.cmp(&b.name))
    });

    let mut seen_targets = BTreeSet::new();
    let mut out = Vec::with_capacity(file_candidates.len() + dir_candidates.len());
    for candidate in file_candidates {
        if seen_targets.insert(candidate.target.canonical_path) {
            out.push(candidate.item);
        }
    }
    for candidate in dir_candidates {
        if !seen_targets.insert(candidate.canonical_path.clone()) {
            continue;
        }
        let inspect_dir = if candidate.is_alias && candidate.canonical_path.is_dir() {
            candidate.canonical_path.as_path()
        } else {
            candidate.path.as_path()
        };
        if flm_model::strata::session::StrataEngine::is_strata_pack_dir(inspect_dir) {
            let mut total_bytes = 0u64;
            match std::fs::read_dir(inspect_dir) {
                Ok(rd) => {
                    for sub_res in rd {
                        match sub_res {
                            Ok(sub) if sub.path().is_file() => match sub.metadata() {
                                Ok(meta) => total_bytes = total_bytes.saturating_add(meta.len()),
                                Err(err) => {
                                    tracing::trace!(error = %err, "failed reading strata file metadata");
                                }
                            },
                            Ok(_) => {}
                            Err(err) => {
                                tracing::trace!(error = %err, "skipping unreadable strata pack entry");
                            }
                        }
                    }
                }
                Err(err) => {
                    tracing::trace!(path = %inspect_dir.display(), error = %err, "cannot scan strata pack directory");
                }
            }
            out.push(InstalledLocalModel {
                name: candidate.name,
                arch: "qwen4exp".to_owned(),
                size_mb: total_bytes.div_euclid(1024 * 1024),
                size_bytes: total_bytes,
                path: candidate.path.display().to_string(),
                status: STATUS_READY.to_owned(),
            });
            continue;
        }
        let mut arch = read_model_arch_from_config(&inspect_dir.join("config.json"));
        let weights = scan_model_dir_weights(inspect_dir);

        if weights.total_bytes > 0 || weights.has_gguf || weights.has_safetensors {
            let status = if !weights.has_safetensors
                && weights.has_gguf
                && let Some(resolved_gguf_arch) = probe_runnable_gguf_arch_and_status(inspect_dir)
            {
                if arch == ARCH_UNKNOWN {
                    arch = resolved_gguf_arch;
                }
                STATUS_READY.to_owned()
            } else {
                flm_config::os_models::classify_weights_status(
                    weights.has_safetensors,
                    weights.has_gguf,
                )
                .map_or(
                    STATUS_READY,
                    flm_config::os_models::LocalModelStatus::as_str,
                )
                .to_owned()
            };
            out.push(InstalledLocalModel {
                name: candidate.name,
                arch,
                size_mb: weights.total_bytes.div_euclid(1024 * 1024),
                size_bytes: weights.total_bytes,
                path: candidate.path.display().to_string(),
                status,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn format_catalogue_weight_size(weight_bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if weight_bytes == 0 {
        "—".to_owned()
    } else if weight_bytes >= GIB {
        let tenths_gib = weight_bytes.saturating_mul(10).div_euclid(GIB);
        format!("{}.{} GiB", tenths_gib.div_euclid(10), tenths_gib % 10)
    } else {
        format!("{} MiB", weight_bytes.div_euclid(MIB).max(1))
    }
}

fn derive_candidate_tier_for_alias(alias: &str, weight_bytes: u64) -> ModelTierSlot {
    flm_chat::models::derive_model_tier_slot_for_alias(alias, weight_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uninstalled_alias_tier_and_size_classification_uses_parameter_metadata() {
        assert_eq!(
            derive_candidate_tier_for_alias("edge0-35b", 0),
            ModelTierSlot::XLarge
        );
        assert_eq!(
            derive_candidate_tier_for_alias("edge0-8b", 0),
            ModelTierSlot::Medium
        );
        assert_eq!(
            derive_candidate_tier_for_alias("qwen3.5-4b", 0),
            ModelTierSlot::Small
        );
        assert_eq!(
            derive_candidate_tier_for_alias("qwen3.5-0.8b", 0),
            ModelTierSlot::Tiny
        );
        assert!(
            flm_chat::models::weight_size_tag_for_model("edge0-35b", 0).contains("20B+"),
            "edge0-35b size tag must be 20B+ XLarge even when uninstalled"
        );
        assert!(
            flm_chat::models::weight_size_tag_for_model("edge0-8b", 0).contains("8B"),
            "edge0-8b size tag must be 8B Medium even when uninstalled"
        );
        assert!(
            flm_chat::models::weight_size_tag_for_model("qwen3.5-4b", 0).contains("4B"),
            "qwen3.5-4b size tag must be 4B Small even when uninstalled"
        );
        assert_eq!(format_catalogue_weight_size(0), "—");
        assert_eq!(format_catalogue_weight_size(4_831_838_208), "4.5 GiB");
    }

    #[test]
    fn test_read_model_arch_from_config_detects_pocket_tts_and_typed_headers() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tts_dir = tmp.path().join("pocket-tts");
        std::fs::create_dir_all(&tts_dir).expect("create pocket-tts dir");
        std::fs::write(tts_dir.join("tts_b6369a24.safetensors"), b"stub").expect("write tts");
        assert_eq!(
            read_model_arch_from_config(&tts_dir.join("config.json")),
            "pocket_tts"
        );

        let vlm_dir = tmp.path().join("Qwen3.5-0.8B");
        std::fs::create_dir_all(&vlm_dir).expect("create vlm dir");
        std::fs::write(
            vlm_dir.join("config.json"),
            r#"{"text_config":{"model_type":"qwen3_5"}}"#,
        )
        .expect("write config.json");
        assert_eq!(
            read_model_arch_from_config(&vlm_dir.join("config.json")),
            "qwen3_5"
        );
    }
}
