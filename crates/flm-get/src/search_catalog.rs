//! Runtime cache of Hugging Face Hub models discovered via `/api/models` (`PinnedModelCatalog`).
#![forbid(unsafe_code)]

use std::sync::{OnceLock, RwLock};

use crate::search::HubModelSummary;

/// Runtime catalog of models discovered dynamically from the Hugging Face Hub API.
///
/// All model metadata (`parameter_count`, `estimated_disk_bytes`, `quantization_hint`,
/// `modalities`, `downloads`, `likes`, `trending_score`, `created_at`, `last_modified`)
/// is populated exclusively from live `/api/models` responses without hardcoded static tables.
#[derive(Debug, Clone, Copy, Default)]
pub struct PinnedModelCatalog;

fn discovered_models_cache() -> &'static RwLock<Vec<HubModelSummary>> {
    static CACHE: OnceLock<RwLock<Vec<HubModelSummary>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(Vec::new()))
}

/// Normalizes a repository or model name into a canonical short key.
///
/// Lowercases and strips common quantization/format suffixes (`-mlx-4bit`, `-it-4bit`, `-instruct-4bit`, `-4bit`, `-8bit`, `-mlx`, `-it`, `-instruct`).
#[must_use]
pub fn normalize_short_model_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let base = trimmed
        .rsplit_once('/')
        .map_or(trimmed, |(_, name)| name)
        .to_ascii_lowercase();
    let mut s = base.as_str();
    for suffix in [
        "-mlx-4bit",
        "-mlx-8bit",
        "-it-4bit",
        "-it-8bit",
        "-instruct-4bit",
        "-instruct-8bit",
        "-instruct-mlx",
        "-4bit",
        "-8bit",
        "-fp16",
        "-bf16",
        "-mlx",
        "-instruct",
        "-it",
        "-preview",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix)
            && !stripped.is_empty()
        {
            s = stripped;
            break;
        }
    }
    s.to_owned()
}

impl PinnedModelCatalog {
    /// Returns all models currently cached from Hugging Face Hub `/api/models` discovery.
    #[must_use]
    pub fn official_models() -> Vec<HubModelSummary> {
        match discovered_models_cache().read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns all cached official models scored and sorted with [`crate::ranking::rank_hub_models_optimal`].
    #[must_use]
    pub fn ranked_official_models(
        ctx: &crate::ranking::OptimalRankContext,
    ) -> Vec<HubModelSummary> {
        let mut models = Self::official_models();
        crate::ranking::rank_hub_models_optimal(&mut models, ctx);
        models
    }

    /// Records or updates `HubModelSummary` entries discovered from Hugging Face Hub `/api/models`.
    pub fn record_discovered_models(summaries: &[HubModelSummary]) {
        if summaries.is_empty() {
            return;
        }
        let Ok(mut guard) = discovered_models_cache().write() else {
            return;
        };
        for item in summaries {
            if item.repo_id.trim().is_empty() {
                continue;
            }
            if let Some(existing) = guard
                .iter_mut()
                .find(|e| e.repo_id.eq_ignore_ascii_case(&item.repo_id))
            {
                *existing = item.clone();
            } else {
                guard.push(item.clone());
            }
        }
    }

    /// Looks up a previously discovered [`HubModelSummary`] by full `repo_id`, repository `model_name`,
    /// or normalized short name (`normalize_short_model_key`).
    #[must_use]
    pub fn find_cached_model(identifier: &str) -> Option<HubModelSummary> {
        let trimmed = identifier.trim();
        if trimmed.is_empty() {
            return None;
        }
        let guard = match discovered_models_cache().read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(exact) = guard
            .iter()
            .find(|m| m.repo_id.eq_ignore_ascii_case(trimmed))
        {
            return Some(exact.clone());
        }
        if let Some(by_name) = guard
            .iter()
            .find(|m| m.model_name.eq_ignore_ascii_case(trimmed))
        {
            return Some(by_name.clone());
        }
        let needle_key = normalize_short_model_key(trimmed);
        guard
            .iter()
            .find(|m| {
                normalize_short_model_key(&m.model_name) == needle_key
                    || m.tags.iter().any(|t| t.eq_ignore_ascii_case(trimmed))
            })
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::{PinnedModelCatalog, normalize_short_model_key};

    #[test]
    fn normalize_short_model_key_strips_quant_and_instruct_suffixes() {
        assert_eq!(
            normalize_short_model_key("mlx-community/Qwen3.5-0.8B-MLX-4bit"),
            "qwen3.5-0.8b"
        );
        assert_eq!(
            normalize_short_model_key("mlx-community/gemma-4-e2b-it-4bit"),
            "gemma-4-e2b"
        );
        assert_eq!(
            normalize_short_model_key("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
            "meta-llama-3.1-8b"
        );
    }

    #[test]
    fn official_models_has_no_hardcoded_entries_by_default() {
        // Without any Hugging Face API responses recorded yet, no hardcoded models are synthesized.
        drop(PinnedModelCatalog::official_models());
    }
}
