//! Hub weight probing, parameter-scale extraction, and tier classification for model aliases (`L168.A.3`, `L173`).

use flm_get::suggested_size_tag_from_weight_bytes;

const KEY_SIBLINGS: &str = "siblings";
const KEY_RFILENAME: &str = "rfilename";
const KEY_PATH: &str = "path";
const KEY_SIZE: &str = "size";
const KEY_LFS: &str = "lfs";
const EXT_SAFETENSORS_DOT: &str = ".safetensors";

fn probed_hub_weight_cache() -> &'static std::sync::Mutex<std::collections::BTreeMap<String, u64>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeMap<String, u64>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::BTreeMap::new()))
}

/// Records live-probed weight bytes for a model alias or Hub repository ID (`L168.A.3`).
pub fn record_probed_hub_weight_bytes(alias_or_repo: &str, bytes: u64) {
    let key = alias_or_repo.trim().to_ascii_lowercase();
    if key.is_empty() || bytes == 0 {
        return;
    }
    let mut guard = probed_hub_weight_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(key, bytes);
}

/// Parses a Hugging Face Hub `/api/models/{owner}/{name}` (`siblings`) or `/tree/{rev}` JSON payload,
/// summing `.safetensors` shard sizes and caching the measured byte count (`L168.A.3`).
#[must_use]
pub fn parse_hub_siblings_weight_bytes(alias_or_repo: &str, json_str: &str) -> Option<u64> {
    let root: serde_json::Value = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "invalid JSON in parse_hub_siblings_weight_bytes");
            return None;
        }
    };
    let entries = if let Some(arr) = root.as_array() {
        arr
    } else {
        root.get(KEY_SIBLINGS)
            .and_then(serde_json::Value::as_array)?
    };
    let mut total_bytes: u64 = 0;
    for item in entries {
        let filename = item
            .get(KEY_RFILENAME)
            .or_else(|| item.get(KEY_PATH))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if !filename.to_ascii_lowercase().ends_with(EXT_SAFETENSORS_DOT)
            || !flm_common::hf_manifest::is_required_model_file(filename)
        {
            continue;
        }
        let shard_size = item
            .get(KEY_SIZE)
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                item.get(KEY_LFS)
                    .and_then(|lfs| lfs.get(KEY_SIZE))
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0);
        total_bytes = total_bytes.saturating_add(shard_size);
    }
    if total_bytes > 0 {
        record_probed_hub_weight_bytes(alias_or_repo, total_bytes);
        Some(total_bytes)
    } else {
        None
    }
}

/// Live-probes the Hugging Face Hub manifest/tree for `alias`, summing `.safetensors` shard sizes (`L168.A.3`).
pub async fn probe_hub_weight_bytes_for_alias(alias: &str) -> Option<u64> {
    let source = match flm_get::HubSource::parse(alias) {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, alias, "HubSource::parse failed in probe_hub_weight_bytes_for_alias");
            return None;
        }
    };
    let client = flm_get::HubClient::new();
    let manifest = match client.fetch_manifest(&source).await {
        Ok(m) => m,
        Err(err) => {
            tracing::debug!(error = %err, repo = %source.repo_id, "fetch_manifest failed in probe_hub_weight_bytes_for_alias");
            return None;
        }
    };
    let bytes: u64 = manifest
        .iter()
        .filter(|f| f.path.to_ascii_lowercase().ends_with(EXT_SAFETENSORS_DOT))
        .map(|f| f.size)
        .sum();
    if bytes > 0 {
        record_probed_hub_weight_bytes(alias, bytes);
        record_probed_hub_weight_bytes(&source.repo_id.to_string(), bytes);
        Some(bytes)
    } else {
        None
    }
}

/// Resolves measured or catalog-pinned weight bytes for `alias` (`L168.A.3`).
#[must_use]
pub fn try_probed_weight_bytes_for_alias(alias: &str) -> Option<u64> {
    let trimmed = alias.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    {
        let guard = probed_hub_weight_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&cached) = guard.get(&lower) {
            return Some(cached);
        }
    }
    let resolved_source = match flm_get::HubSource::parse(trimmed) {
        Ok(s) => Some(s),
        Err(err) => {
            tracing::trace!(error = %err, alias = trimmed, "alias is not a HubSource in try_probed_weight_bytes_for_alias");
            None
        }
    };
    let start_dir = std::env::current_dir().unwrap_or_else(|err| {
        tracing::trace!(error = %err, "current_dir unavailable in try_probed_weight_bytes_for_alias");
        std::path::PathBuf::from(".")
    });
    let dir_names = flm_get::candidate_folder_names(trimmed);
    for candidate_root in crate::catalogue::candidate_model_roots(&start_dir) {
        for dir_name in &dir_names {
            let local_dir = candidate_root.join(dir_name);
            if let Some(local_bytes) =
                crate::catalogue::probe_weight_bytes_from_safetensors_dir(&local_dir)
            {
                record_probed_hub_weight_bytes(&lower, local_bytes);
                if let Some(ref src) = resolved_source {
                    record_probed_hub_weight_bytes(&src.repo_id.to_string(), local_bytes);
                }
                return Some(local_bytes);
            }
        }
    }
    let resolved_repo = resolved_source.map(|s| s.repo_id.to_string());
    if let Some(ref repo_str) = resolved_repo {
        let guard = probed_hub_weight_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&cached) = guard.get(&repo_str.to_ascii_lowercase()) {
            return Some(cached);
        }
    }
    if let Some(cached) = flm_get::PinnedModelCatalog::find_cached_model(trimmed)
        && let Some(bytes) = cached.estimated_disk_bytes.filter(|&b| b > 0)
    {
        return Some(bytes);
    }
    if let Some(ref repo_str) = resolved_repo
        && let Some(cached) = flm_get::PinnedModelCatalog::find_cached_model(repo_str)
        && let Some(bytes) = cached.estimated_disk_bytes.filter(|&b| b > 0)
    {
        return Some(bytes);
    }
    None
}

/// Returns the probed or catalog-pinned weight size in bytes for `alias` (or parameter-derived
/// 4-bit footprint for known curated short aliases when uninstalled/offline).
#[must_use]
pub fn estimated_weight_bytes_for_alias(alias: &str) -> u64 {
    if let Some(bytes) = try_probed_weight_bytes_for_alias(alias) {
        bytes
    } else if flm_get::alias::resolve_short_alias(alias).is_some()
        && let Some(tenths_b) = infer_parameter_tenths_billions(alias)
    {
        synthetic_q4_bytes_from_tenths_billions(tenths_b)
    } else {
        tracing::debug!(
            alias = %alias,
            "no probed or catalog-pinned weight byte size found for model alias"
        );
        0
    }
}

fn parse_tenths_billions_token(num_part: &str) -> Option<u32> {
    if num_part.is_empty() || num_part.starts_with('a') {
        return None;
    }
    let tenths = if let Some((whole_s, frac_s)) = num_part.split_once('.') {
        let whole = match whole_s.parse::<u32>() {
            Ok(v) => v,
            Err(_err) => return None,
        };
        let first_frac = frac_s.chars().next()?.to_digit(10)?;
        if !frac_s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        whole.checked_mul(10)?.checked_add(first_frac)?
    } else {
        let whole = match num_part.parse::<u32>() {
            Ok(v) => v,
            Err(_err) => return None,
        };
        whole.checked_mul(10)?
    };
    (1..=20_000).contains(&tenths).then_some(tenths)
}

/// Infers total parameter count in tenths of a billion (`8` = `0.8B`, `40` = `4B`, `80` = `8B`, `350` = `35B`)
/// from a model alias or canonical repository name (`L173`).
#[must_use]
pub fn infer_parameter_tenths_billions(id: &str) -> Option<u32> {
    let canonical = flm_get::alias::resolve_short_alias(id).unwrap_or(id);
    for candidate in [canonical, id.trim()] {
        for sep_tok in candidate.to_ascii_lowercase().split(['/', '-', '_']) {
            if let Some(num_part) = sep_tok.strip_suffix('b')
                && let Some(tenths) = parse_tenths_billions_token(num_part)
            {
                return Some(tenths);
            }
        }
    }
    None
}

const SYNTHETIC_Q4_BYTES_PER_TENTH_BILLION: u64 = 65_000_000;

fn synthetic_q4_bytes_from_tenths_billions(tenths_b: u32) -> u64 {
    // ~0.65 GB/B for 4-bit affine checkpoints including BF16 embeddings/norms (`10` tenths = `1.0B` -> ~650 MB)
    u64::from(tenths_b).saturating_mul(SYNTHETIC_Q4_BYTES_PER_TENTH_BILLION)
}

/// Derives the canonical [`flm_config::ModelTierSlot`] for `id` using measured `weight_bytes` when
/// installed or alias parameter metadata when uninstalled (`weight_bytes == 0`, `L173`).
#[must_use]
pub fn derive_model_tier_slot_for_alias(id: &str, weight_bytes: u64) -> flm_config::ModelTierSlot {
    use flm_config::ModelTierSlot;

    if let Some(tenths_b) = infer_parameter_tenths_billions(id) {
        return if tenths_b >= 250 {
            ModelTierSlot::XLarge
        } else if tenths_b >= 110 {
            ModelTierSlot::Large
        } else if tenths_b >= 60 {
            ModelTierSlot::Medium
        } else if tenths_b >= 30 {
            ModelTierSlot::Small
        } else {
            ModelTierSlot::Tiny
        };
    }

    if weight_bytes >= 15_000_000_000 {
        ModelTierSlot::XLarge
    } else if weight_bytes >= 7_500_000_000 {
        ModelTierSlot::Large
    } else if weight_bytes >= 4_100_000_000 {
        ModelTierSlot::Medium
    } else if weight_bytes >= 1_500_000_000 {
        ModelTierSlot::Small
    } else {
        ModelTierSlot::Tiny
    }
}

/// Returns the effective weight byte count for `id`, preferring probed/on-disk metadata and
/// falling back to the alias's `Q4` parameter estimate when uninstalled (`L173`).
#[must_use]
pub fn effective_weight_bytes_for_alias(id: &str) -> u64 {
    let probed = estimated_weight_bytes_for_alias(id);
    if probed > 0 {
        probed
    } else if let Some(tenths_b) = infer_parameter_tenths_billions(id) {
        synthetic_q4_bytes_from_tenths_billions(tenths_b)
    } else {
        0
    }
}

/// Returns the human-readable suggested size tag for a model given its ID and on-disk byte count.
#[must_use]
pub fn weight_size_tag_for_model(id: &str, disk_bytes: u64) -> &'static str {
    let effective_bytes = if disk_bytes > 0 {
        disk_bytes
    } else {
        effective_weight_bytes_for_alias(id)
    };
    suggested_size_tag_from_weight_bytes(effective_bytes)
}
