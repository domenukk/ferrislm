//! Surgical `toml_edit::DocumentMut` helpers for `[model_tiers]` catalogue, active-slot, and tag patches.

use super::document::{ensure_subtable, table_has_comments};
use crate::{
    error::ConfigError,
    model_tiers::{
        ModelRuntimeFamily, OsSystemModelEntryConfig, OsSystemProviderPreset, RemoteApiKeyRef,
        RemoteModelEntryConfig,
    },
    schema::FlmConfig,
    tiers::ModelTierSlot,
};

const SECTION_MODEL_TIERS: &str = "model_tiers";
const KEY_REMOTE_MODELS: &str = "remote_models";
const KEY_OS_SYSTEM_MODELS: &str = "os_system_models";
const KEY_LOCAL_TAGS: &str = "local_tags";
const KEY_CANDIDATE_TIERS: &str = "candidate_tiers";
const KEY_ACTIVE: &str = "active";
const KEY_ID: &str = "id";
const KEY_PRESET: &str = "preset";
const KEY_ENABLED: &str = "enabled";
const KEY_REMOTE_MODEL_ID: &str = "remote_model_id";
const KEY_SMALL_CLOUD: &str = "small_cloud";
const KEY_LARGE_CLOUD: &str = "large_cloud";

/// Validates and normalizes a [`RemoteModelEntryConfig`] and optional active cloud tier slot.
pub(super) fn validate_and_normalize_remote_entry(
    entry: &RemoteModelEntryConfig,
    assign_active_tier: Option<ModelTierSlot>,
) -> Result<(RemoteModelEntryConfig, String), ConfigError> {
    let mut normalized = entry.clone();
    if normalized.resolved_remote_model_id().is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.remote_models.remote_model_id".to_owned(),
            value: String::new(),
            expected: "an explicit non-empty provider model identifier".to_owned(),
        });
    }
    if normalized.resolved_endpoint_url().trim().is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.remote_models.endpoint_url".to_owned(),
            value: normalized.endpoint_url.clone(),
            expected: "an explicit non-empty HTTP/HTTPS endpoint URL".to_owned(),
        });
    }
    let resolved_id = normalized.resolved_id();
    normalized.id.clone_from(&resolved_id);
    normalized.display_name = normalized
        .display_name
        .take()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if let Some(raw_key) = normalized.api_key.take() {
        let trimmed = raw_key.trim();
        if !trimmed.is_empty() {
            let parsed_ref = trimmed.parse::<RemoteApiKeyRef>()?;
            normalized.api_key_ref = Some(parsed_ref);
        }
    }
    if let Some(slot) = assign_active_tier {
        if !slot.is_cloud() {
            return Err(ConfigError::InvalidValue {
                key: format!("model_tiers.active.{slot}"),
                value: resolved_id,
                expected: "cloud tier slot (`small_cloud` or `large_cloud`) for remote model"
                    .to_owned(),
            });
        }
        normalized.candidate_tiers.insert(slot);
    }
    Ok((normalized, resolved_id))
}

fn remote_table_matches_id(tbl: &toml_edit::Table, target_id: &str) -> bool {
    if let Some(id_str) = tbl.get(KEY_ID).and_then(toml_edit::Item::as_str) {
        let trimmed = id_str.trim();
        if !trimmed.is_empty() {
            return trimmed.eq_ignore_ascii_case(target_id);
        }
    }
    match toml::from_str::<RemoteModelEntryConfig>(&tbl.to_string()) {
        Ok(parsed) => parsed.resolved_id().eq_ignore_ascii_case(target_id),
        Err(err) => {
            tracing::trace!(
                error = %err,
                "skipping unparseable remote_models table during surgical ID lookup"
            );
            false
        }
    }
}

fn remote_table_matches_id_or_slug(tbl: &toml_edit::Table, needle: &str) -> bool {
    if remote_table_matches_id(tbl, needle) {
        return true;
    }
    tbl.get(KEY_REMOTE_MODEL_ID)
        .and_then(toml_edit::Item::as_str)
        .is_some_and(|slug| slug.trim().eq_ignore_ascii_case(needle))
}

fn inline_remote_table_matches_id(inline: &toml_edit::InlineTable, target_id: &str) -> bool {
    if let Some(id_str) = inline.get(KEY_ID).and_then(toml_edit::Value::as_str) {
        let trimmed = id_str.trim();
        if !trimmed.is_empty() {
            return trimmed.eq_ignore_ascii_case(target_id);
        }
    }
    let tbl = inline.clone().into_table();
    remote_table_matches_id(&tbl, target_id)
}

fn inline_remote_table_matches_id_or_slug(inline: &toml_edit::InlineTable, needle: &str) -> bool {
    if inline_remote_table_matches_id(inline, needle) {
        return true;
    }
    inline
        .get(KEY_REMOTE_MODEL_ID)
        .and_then(toml_edit::Value::as_str)
        .is_some_and(|slug| slug.trim().eq_ignore_ascii_case(needle))
}

fn os_table_matches_preset(
    tbl: &toml_edit::Table,
    preset: OsSystemProviderPreset,
    canonical_id: &str,
) -> bool {
    if let Some(id_str) = tbl.get(KEY_ID).and_then(toml_edit::Item::as_str) {
        let trimmed = id_str.trim();
        if !trimmed.is_empty()
            && (trimmed.eq_ignore_ascii_case(canonical_id)
                || OsSystemProviderPreset::from_id_or_slug(trimmed) == Some(preset))
        {
            return true;
        }
    }
    if let Some(preset_str) = tbl.get(KEY_PRESET).and_then(toml_edit::Item::as_str)
        && OsSystemProviderPreset::from_id_or_slug(preset_str) == Some(preset)
    {
        return true;
    }
    match toml::from_str::<OsSystemModelEntryConfig>(&tbl.to_string()) {
        Ok(parsed) => {
            parsed.preset == preset || parsed.resolved_id().eq_ignore_ascii_case(canonical_id)
        }
        Err(err) => {
            tracing::trace!(
                error = %err,
                "skipping unparseable os_system_models table during surgical lookup"
            );
            false
        }
    }
}

fn sync_toml_table_in_place(target: &mut toml_edit::Table, desired: &toml_edit::Table) {
    let stale_keys: Vec<String> = target
        .iter()
        .filter(|(k, _)| !desired.contains_key(k))
        .map(|(k, _)| k.to_owned())
        .collect();
    for stale in stale_keys {
        target.remove(&stale);
    }
    for (k, desired_item) in desired {
        if let Some(existing_item) = target.get_mut(k)
            && let (Some(existing_val), Some(desired_val)) =
                (existing_item.as_value_mut(), desired_item.as_value())
        {
            let prefix = existing_val.decor().prefix().cloned();
            let suffix = existing_val.decor().suffix().cloned();
            *existing_val = desired_val.clone();
            if let Some(p) = prefix {
                existing_val.decor_mut().set_prefix(p);
            }
            if let Some(s) = suffix {
                existing_val.decor_mut().set_suffix(s);
            }
            continue;
        }
        target.insert(k, desired_item.clone());
    }
}

fn ensure_implicit_model_tiers_item(doc: &mut toml_edit::DocumentMut) -> &mut toml_edit::Item {
    match doc.as_table().get(SECTION_MODEL_TIERS) {
        Some(toml_edit::Item::Table(_)) => {}
        Some(toml_edit::Item::Value(toml_edit::Value::InlineTable(it))) => {
            let tbl = it.clone().into_table();
            doc[SECTION_MODEL_TIERS] = toml_edit::Item::Table(tbl);
        }
        _ => {
            let mut tbl = toml_edit::Table::new();
            tbl.set_implicit(true);
            doc[SECTION_MODEL_TIERS] = toml_edit::Item::Table(tbl);
        }
    }
    &mut doc[SECTION_MODEL_TIERS]
}

fn value_decor_has_comments(decor: &toml_edit::Decor) -> bool {
    decor
        .prefix()
        .and_then(toml_edit::RawString::as_str)
        .is_some_and(|s| s.contains('#'))
        || decor
            .suffix()
            .and_then(toml_edit::RawString::as_str)
            .is_some_and(|s| s.contains('#'))
}

fn item_table_like_is_empty_without_comments(item: &toml_edit::Item) -> bool {
    match item {
        toml_edit::Item::Table(tbl) => tbl.is_empty() && !table_has_comments(tbl),
        toml_edit::Item::Value(toml_edit::Value::InlineTable(it)) => {
            it.is_empty() && !value_decor_has_comments(it.decor())
        }
        _ => false,
    }
}

fn prune_empty_implicit_model_tiers(doc: &mut toml_edit::DocumentMut) {
    let remove = doc
        .get(SECTION_MODEL_TIERS)
        .and_then(toml_edit::Item::as_table)
        .is_some_and(|tbl| tbl.is_implicit() && tbl.is_empty() && !table_has_comments(tbl));
    if remove {
        doc.remove(SECTION_MODEL_TIERS);
    }
}

/// Surgically sets or clears `[model_tiers.active.<slot>]` in `doc`, clearing any other active
/// slot currently holding `model_id` (`eq_ignore_ascii_case`) and preserving inline sibling keys.
pub(super) fn apply_exclusive_active_tier_slot_to_toml(
    doc: &mut toml_edit::DocumentMut,
    slot: ModelTierSlot,
    model_id: Option<&str>,
) {
    if let Some(id) = model_id {
        let active_item = ensure_subtable(doc, SECTION_MODEL_TIERS, KEY_ACTIVE);
        if let Some(active_like) = active_item.as_table_like_mut() {
            let conflicting_keys: Vec<String> = active_like
                .iter()
                .filter(|&(k, v)| {
                    k != slot.as_str()
                        && v.as_str()
                            .is_some_and(|s| s.trim().eq_ignore_ascii_case(id))
                })
                .map(|(k, _)| k.to_owned())
                .collect();
            for other_key in conflicting_keys {
                active_like.remove(&other_key);
            }
            active_like.insert(slot.as_str(), toml_edit::value(id));
        }
        return;
    }

    if let Some(tiers_like) = doc
        .get_mut(SECTION_MODEL_TIERS)
        .and_then(toml_edit::Item::as_table_like_mut)
    {
        let remove_empty_active = if let Some(active_item) = tiers_like.get_mut(KEY_ACTIVE) {
            if active_item
                .as_table_like_mut()
                .is_some_and(|t| t.remove(slot.as_str()).is_some())
            {
                tracing::debug!(slot = %slot.as_str(), "removed active tier slot from toml");
            }
            item_table_like_is_empty_without_comments(active_item)
        } else {
            false
        };
        if remove_empty_active {
            tiers_like.remove(KEY_ACTIVE);
        }
    }
    prune_empty_implicit_model_tiers(doc);
}

/// Surgically upserts one `[[model_tiers.remote_models]]` table (and optional active cloud slot)
/// inside `doc`, deduplicating duplicate canonical entries and preserving user comments.
pub(super) fn apply_upsert_remote_catalogue_model_to_toml(
    doc: &mut toml_edit::DocumentMut,
    entry: &RemoteModelEntryConfig,
    assign_active_tier: Option<ModelTierSlot>,
) -> Result<(), ConfigError> {
    let (normalized, resolved_id) = validate_and_normalize_remote_entry(entry, assign_active_tier)?;
    let entry_doc =
        toml_edit::ser::to_document(&normalized).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?;
    let fresh_table = entry_doc.as_table();

    if let Some(tiers_tbl) = ensure_implicit_model_tiers_item(doc).as_table_mut() {
        match tiers_tbl.get_mut(KEY_REMOTE_MODELS) {
            Some(toml_edit::Item::ArrayOfTables(aot)) => {
                let matching_indices: Vec<usize> = aot
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tbl)| {
                        remote_table_matches_id(tbl, &resolved_id).then_some(idx)
                    })
                    .collect();
                if let Some((&first_idx, rest)) = matching_indices.split_first() {
                    if let Some(existing_tbl) = aot.get_mut(first_idx) {
                        sync_toml_table_in_place(existing_tbl, fresh_table);
                    }
                    for &dup_idx in rest.iter().rev() {
                        aot.remove(dup_idx);
                    }
                } else {
                    aot.push(fresh_table.clone());
                }
            }
            Some(toml_edit::Item::Value(toml_edit::Value::Array(arr))) if !arr.is_empty() => {
                let matching_indices: Vec<usize> = arr
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, val)| {
                        val.as_inline_table()
                            .is_some_and(|inline| {
                                inline_remote_table_matches_id(inline, &resolved_id)
                            })
                            .then_some(idx)
                    })
                    .collect();
                let fresh_inline = fresh_table.clone().into_inline_table();
                if let Some((&first_idx, rest)) = matching_indices.split_first() {
                    if let Some(val) = arr.get_mut(first_idx) {
                        let prefix = val.decor().prefix().cloned();
                        let suffix = val.decor().suffix().cloned();
                        *val = toml_edit::Value::InlineTable(fresh_inline);
                        if let Some(p) = prefix {
                            val.decor_mut().set_prefix(p);
                        }
                        if let Some(s) = suffix {
                            val.decor_mut().set_suffix(s);
                        }
                    }
                    for &dup_idx in rest.iter().rev() {
                        arr.remove(dup_idx);
                    }
                } else {
                    arr.push(fresh_inline);
                }
            }
            _ => {
                let mut aot = toml_edit::ArrayOfTables::new();
                aot.push(fresh_table.clone());
                tiers_tbl.insert(KEY_REMOTE_MODELS, toml_edit::Item::ArrayOfTables(aot));
            }
        }
    }

    if let Some(slot) = assign_active_tier {
        apply_exclusive_active_tier_slot_to_toml(doc, slot, Some(resolved_id.as_str()));
    }
    Ok(())
}

/// Surgically removes a `[[model_tiers.remote_models]]` entry matching `id` from `doc` and clears
/// any `small_cloud` / `large_cloud` active slot referencing `id`, leaving comments, inline local
/// tiers, and sibling remote models intact.
pub(super) fn apply_remove_remote_catalogue_model_to_toml(
    doc: &mut toml_edit::DocumentMut,
    id: &str,
) -> Result<(), ConfigError> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.remote_models.id".to_owned(),
            value: id.to_owned(),
            expected: "non-empty remote catalogue model identifier".to_owned(),
        });
    }

    if let Some(tiers_like) = doc
        .get_mut(SECTION_MODEL_TIERS)
        .and_then(toml_edit::Item::as_table_like_mut)
    {
        let mut clear_remote_models_key = false;
        match tiers_like.get_mut(KEY_REMOTE_MODELS) {
            Some(toml_edit::Item::ArrayOfTables(aot)) => {
                let matching_indices: Vec<usize> = aot
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tbl)| remote_table_matches_id(tbl, trimmed).then_some(idx))
                    .collect();
                for idx in matching_indices.into_iter().rev() {
                    aot.remove(idx);
                }
                clear_remote_models_key = aot.is_empty();
            }
            Some(toml_edit::Item::Value(toml_edit::Value::Array(arr))) => {
                arr.retain(|v| {
                    !v.as_inline_table()
                        .is_some_and(|inline| inline_remote_table_matches_id(inline, trimmed))
                });
                clear_remote_models_key = arr.is_empty() && !value_decor_has_comments(arr.decor());
            }
            _ => {}
        }
        if clear_remote_models_key {
            tiers_like.remove(KEY_REMOTE_MODELS);
        }

        let remove_empty_active = if let Some(active_item) = tiers_like.get_mut(KEY_ACTIVE) {
            if let Some(active_like) = active_item.as_table_like_mut() {
                for cloud_key in [KEY_SMALL_CLOUD, KEY_LARGE_CLOUD] {
                    let matches = active_like
                        .get(cloud_key)
                        .and_then(toml_edit::Item::as_str)
                        .is_some_and(|s| s.trim().eq_ignore_ascii_case(trimmed));
                    if matches {
                        active_like.remove(cloud_key);
                    }
                }
            }
            item_table_like_is_empty_without_comments(active_item)
        } else {
            false
        };
        if remove_empty_active {
            tiers_like.remove(KEY_ACTIVE);
        }
    }

    prune_empty_implicit_model_tiers(doc);
    Ok(())
}

/// Surgically toggles `[[model_tiers.os_system_models]]` for `id` and clears active local slots
/// referencing `id` when `enabled == false`.
pub(super) fn apply_set_os_system_catalogue_model_enabled_to_toml(
    doc: &mut toml_edit::DocumentMut,
    id: &str,
    enabled: bool,
) -> Result<(), ConfigError> {
    let Some(preset) = OsSystemProviderPreset::from_id_or_slug(id) else {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.os_system_models.id".to_owned(),
            value: id.to_owned(),
            expected: format!("known OS system model identifier (unknown '{id}')"),
        });
    };
    let canonical_id = preset.canonical_catalogue_id();
    let mut default_entry = OsSystemModelEntryConfig::from_preset(preset);
    default_entry.enabled = enabled;
    let entry_doc =
        toml_edit::ser::to_document(&default_entry).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })?;
    let fresh_table = entry_doc.as_table();

    if let Some(tiers_tbl) = ensure_implicit_model_tiers_item(doc).as_table_mut() {
        match tiers_tbl.get_mut(KEY_OS_SYSTEM_MODELS) {
            Some(toml_edit::Item::ArrayOfTables(aot)) => {
                let matching_indices: Vec<usize> = aot
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tbl)| {
                        os_table_matches_preset(tbl, preset, canonical_id).then_some(idx)
                    })
                    .collect();
                if let Some((&first_idx, rest)) = matching_indices.split_first() {
                    if let Some(existing_tbl) = aot.get_mut(first_idx) {
                        existing_tbl.insert(KEY_ENABLED, toml_edit::value(enabled));
                    }
                    for &dup_idx in rest.iter().rev() {
                        aot.remove(dup_idx);
                    }
                } else {
                    aot.push(fresh_table.clone());
                }
            }
            Some(toml_edit::Item::Value(toml_edit::Value::Array(arr))) if !arr.is_empty() => {
                let matching_indices: Vec<usize> = arr
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, val)| {
                        val.as_inline_table()
                            .is_some_and(|inline| {
                                let tbl = inline.clone().into_table();
                                os_table_matches_preset(&tbl, preset, canonical_id)
                            })
                            .then_some(idx)
                    })
                    .collect();
                if let Some((&first_idx, rest)) = matching_indices.split_first() {
                    if let Some(inline) = arr
                        .get_mut(first_idx)
                        .and_then(toml_edit::Value::as_inline_table_mut)
                    {
                        inline.insert(KEY_ENABLED, toml_edit::Value::from(enabled));
                    }
                    for &dup_idx in rest.iter().rev() {
                        arr.remove(dup_idx);
                    }
                } else {
                    arr.push(fresh_table.clone().into_inline_table());
                }
            }
            _ => {
                let mut aot = toml_edit::ArrayOfTables::new();
                aot.push(fresh_table.clone());
                tiers_tbl.insert(KEY_OS_SYSTEM_MODELS, toml_edit::Item::ArrayOfTables(aot));
            }
        }

        if !enabled {
            let remove_empty_active = if let Some(active_item) = tiers_tbl.get_mut(KEY_ACTIVE) {
                if let Some(active_like) = active_item.as_table_like_mut() {
                    for local_slot in ModelTierSlot::LOCAL_TIERS {
                        let matches = active_like
                            .get(local_slot.as_str())
                            .and_then(toml_edit::Item::as_str)
                            .is_some_and(|s| {
                                let trimmed = s.trim();
                                trimmed.eq_ignore_ascii_case(canonical_id)
                                    || OsSystemProviderPreset::from_id_or_slug(trimmed)
                                        == Some(preset)
                            });
                        if matches {
                            active_like.remove(local_slot.as_str());
                        }
                    }
                }
                item_table_like_is_empty_without_comments(active_item)
            } else {
                false
            };
            if remove_empty_active {
                tiers_tbl.remove(KEY_ACTIVE);
            }
        }
    }

    Ok(())
}

fn single_tier_array_item(tier: ModelTierSlot) -> toml_edit::Item {
    let mut arr = toml_edit::Array::new();
    arr.push(tier.as_str());
    toml_edit::value(arr)
}

/// Surgically updates `candidate_tiers = [tier]` for `model_id` inside `[[model_tiers.remote_models]]`
/// or `[model_tiers.local_tags.<model_id>]`, preserving comments and sibling configuration.
pub(super) fn apply_set_model_size_tier_tag_to_toml(
    doc: &mut toml_edit::DocumentMut,
    merged_user_cfg: &FlmConfig,
    model_id: &str,
    tier: ModelTierSlot,
) -> Result<(), ConfigError> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.size_tier_tag".to_owned(),
            value: model_id.to_owned(),
            expected: "model_id cannot be empty".to_owned(),
        });
    }

    let exists_in_doc_remote = doc
        .get(SECTION_MODEL_TIERS)
        .and_then(toml_edit::Item::as_table_like)
        .and_then(|t| t.get(KEY_REMOTE_MODELS))
        .is_some_and(|item| match item {
            toml_edit::Item::ArrayOfTables(aot) => aot
                .iter()
                .any(|tbl| remote_table_matches_id_or_slug(tbl, trimmed)),
            toml_edit::Item::Value(toml_edit::Value::Array(arr)) => arr.iter().any(|v| {
                v.as_inline_table()
                    .is_some_and(|it| inline_remote_table_matches_id_or_slug(it, trimmed))
            }),
            _ => false,
        });

    let merged_remote = merged_user_cfg.model_tiers.find_remote_model(trimmed);
    let is_cloud_model = exists_in_doc_remote
        || merged_remote.is_some()
        || merged_user_cfg
            .model_tiers
            .classify_model_runtime_family(trimmed)
            == ModelRuntimeFamily::CloudApi
        || ModelRuntimeFamily::from_model_id(trimmed) == ModelRuntimeFamily::CloudApi
        || trimmed.starts_with("cloud:");

    if is_cloud_model && tier.is_local() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.size_tier_tag".to_owned(),
            value: trimmed.to_owned(),
            expected: format!("cannot tag cloud model '{trimmed}' with local size tier '{tier}'"),
        });
    }
    if !is_cloud_model && tier.is_cloud() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.size_tier_tag".to_owned(),
            value: trimmed.to_owned(),
            expected: format!(
                "cannot tag local/OS model '{trimmed}' with cloud size tier '{tier}'"
            ),
        });
    }

    if exists_in_doc_remote {
        if let Some(tiers_like) = doc
            .get_mut(SECTION_MODEL_TIERS)
            .and_then(toml_edit::Item::as_table_like_mut)
        {
            match tiers_like.get_mut(KEY_REMOTE_MODELS) {
                Some(toml_edit::Item::ArrayOfTables(aot)) => {
                    for tbl in aot.iter_mut() {
                        if remote_table_matches_id_or_slug(tbl, trimmed) {
                            tbl.insert(KEY_CANDIDATE_TIERS, single_tier_array_item(tier));
                        }
                    }
                }
                Some(toml_edit::Item::Value(toml_edit::Value::Array(arr))) => {
                    for val in arr.iter_mut() {
                        if let Some(inline) = val.as_inline_table_mut()
                            && inline_remote_table_matches_id_or_slug(inline, trimmed)
                        {
                            let mut tier_arr = toml_edit::Array::new();
                            tier_arr.push(tier.as_str());
                            inline.insert(KEY_CANDIDATE_TIERS, toml_edit::Value::Array(tier_arr));
                        }
                    }
                }
                _ => {}
            }
        }
        return Ok(());
    }

    if let Some(sys_remote) = merged_remote {
        let mut materialized = sys_remote.clone();
        materialized.id = materialized.resolved_id();
        if let Some(raw_key) = materialized.api_key.take() {
            let trimmed_key = raw_key.trim();
            if !trimmed_key.is_empty() {
                match trimmed_key.parse::<RemoteApiKeyRef>() {
                    Ok(parsed_ref) => {
                        if materialized.api_key_ref.is_none() {
                            materialized.api_key_ref = Some(parsed_ref);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            model_id = %materialized.id,
                            "scrubbing non-reference literal api_key when promoting remote model tag"
                        );
                    }
                }
            }
        }
        materialized.candidate_tiers.clear();
        materialized.candidate_tiers.insert(tier);
        return apply_upsert_remote_catalogue_model_to_toml(doc, &materialized, None);
    }

    if is_cloud_model {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.size_tier_tag".to_owned(),
            value: trimmed.to_owned(),
            expected: format!(
                "cloud model '{trimmed}' is not registered in model_tiers.remote_models"
            ),
        });
    }

    let local_tags_item = ensure_subtable(doc, SECTION_MODEL_TIERS, KEY_LOCAL_TAGS);
    if let Some(local_tags_tbl) = local_tags_item.as_table_mut() {
        local_tags_tbl.set_implicit(true);
        match local_tags_tbl.get(trimmed) {
            Some(toml_edit::Item::Table(_)) => {}
            Some(toml_edit::Item::Value(toml_edit::Value::InlineTable(it))) => {
                let tbl = it.clone().into_table();
                local_tags_tbl.insert(trimmed, toml_edit::Item::Table(tbl));
            }
            _ => {
                local_tags_tbl.insert(trimmed, toml_edit::Item::Table(toml_edit::Table::new()));
            }
        }
        if let Some(model_tag_tbl) = local_tags_tbl
            .get_mut(trimmed)
            .and_then(toml_edit::Item::as_table_like_mut)
        {
            model_tag_tbl.insert(KEY_CANDIDATE_TIERS, single_tier_array_item(tier));
        }
    }
    Ok(())
}
