//! Structural multi-format `HuggingFace` repository file selection for browser OPFS (`L191.B`).
//!
//! Selects the exact inference file subset for `SafeTensors`, standalone/sharded `GGUF`, and
//! `Strata` latent-MoE packs (`MobileLowRam` profile) strictly from repository file layout without
//! hardcoded model names.

use std::collections::BTreeSet;

use flm_common::hf_manifest::{
    FILE_CHAT_TEMPLATE_JINJA, FILE_CONFIG_JSON, FILE_GENERATION_CONFIG_JSON,
    FILE_TOKENIZER_CONFIG_JSON, FILE_TOKENIZER_JSON, is_required_model_file,
    validate_relative_path,
};
use flm_get::{
    RepoId, RepoTreeEntry, TreeEntryType,
    hub::select_gguf_candidates_or_default,
    strata_pack::{STRATA_DIR_SCALES_PREFIX, StrataPackFileRole, classify_strata_pack_file},
};

use super::types::{HfRepoSpec, HfSiblingEntry};
use crate::{
    error::{Result, WebError},
    verified_dir::{OpfsCheckpointFormat, is_primary_gguf_weight_file},
};

const FALLBACK_LOCAL_OWNER: &str = "local";
const FALLBACK_LOCAL_REPO: &str = "model";

fn normalize_sibling_path(raw: &str) -> &str {
    raw.trim().trim_start_matches("./")
}

fn is_top_level_companion_metadata(clean_path: &str) -> bool {
    if clean_path.contains('/') {
        return false;
    }
    let lower = clean_path.to_ascii_lowercase();
    lower == FILE_CONFIG_JSON
        || lower == FILE_GENERATION_CONFIG_JSON
        || lower == FILE_TOKENIZER_JSON
        || lower == FILE_TOKENIZER_CONFIG_JSON
        || lower == FILE_CHAT_TEMPLATE_JINJA
}

fn is_browser_strata_mobile_file(clean_path: &str, has_q4: bool) -> bool {
    match classify_strata_pack_file(clean_path) {
        StrataPackFileRole::ModelManifest
        | StrataPackFileRole::CoreSkeleton
        | StrataPackFileRole::CoreExperts
        | StrataPackFileRole::CoreNativeExperts
        | StrataPackFileRole::CoreLabels
        | StrataPackFileRole::CoreIndex
        | StrataPackFileRole::CoreColumnScale
        | StrataPackFileRole::CoreTokenizer
        | StrataPackFileRole::CorePleTable
        | StrataPackFileRole::LatentDenseQ4 => true,
        StrataPackFileRole::LatentDenseQ8 => !has_q4,
        StrataPackFileRole::AuxiliaryDensePool
        | StrataPackFileRole::OptionalMtp
        | StrataPackFileRole::OptionalMmproj
        | StrataPackFileRole::OptionalProfile => false,
        StrataPackFileRole::Metadata => {
            let lower = clean_path.to_ascii_lowercase();
            lower.starts_with(STRATA_DIR_SCALES_PREFIX)
                || (!clean_path.contains('/')
                    && (lower == FILE_GENERATION_CONFIG_JSON
                        || lower == FILE_TOKENIZER_JSON
                        || lower == FILE_TOKENIZER_CONFIG_JSON
                        || lower == FILE_CHAT_TEMPLATE_JINJA))
        }
    }
}

fn build_diagnostic_repo_id(upstream_repo: &str) -> Result<RepoId> {
    let trimmed = upstream_repo.trim().trim_matches('/');
    let (owner_raw, name_raw) = match trimmed.split_once('/') {
        Some((o, n)) if !o.is_empty() && !n.is_empty() => (o, n),
        _ if !trimmed.is_empty() => (FALLBACK_LOCAL_OWNER, trimmed),
        _ => (FALLBACK_LOCAL_OWNER, FALLBACK_LOCAL_REPO),
    };
    match RepoId::new(owner_raw, name_raw) {
        Ok(id) => Ok(id),
        Err(err) => {
            tracing::debug!(repo = %upstream_repo, error = %err, "Using fallback RepoId for GGUF selection");
            RepoId::new(FALLBACK_LOCAL_OWNER, FALLBACK_LOCAL_REPO).map_err(|fallback_err| {
                WebError::Manifest(format!("Invalid fallback RepoId: {fallback_err}"))
            })
        }
    }
}

fn select_gguf_siblings<'a>(
    spec: &HfRepoSpec,
    valid_siblings: &[&'a HfSiblingEntry],
) -> Result<Vec<&'a HfSiblingEntry>> {
    let gguf_entries: Vec<RepoTreeEntry> = valid_siblings
        .iter()
        .filter(|s| is_primary_gguf_weight_file(normalize_sibling_path(&s.rfilename)))
        .map(|s| {
            let entry_size = match (&s.lfs, s.size) {
                (Some(lfs), _) => lfs.size,
                (None, Some(sz)) => sz,
                (None, None) => 0,
            };
            let oid_str = match &s.blob_id {
                Some(id) => id.clone(),
                None => String::new(),
            };
            RepoTreeEntry {
                entry_type: TreeEntryType::File,
                path: normalize_sibling_path(&s.rfilename).to_owned(),
                size: entry_size,
                oid: oid_str,
                lfs: None,
            }
        })
        .collect();

    let repo_id = build_diagnostic_repo_id(spec.upstream_repo_id())?;
    let selected =
        select_gguf_candidates_or_default(&gguf_entries, &repo_id, spec.effective_quant())
            .map_err(|err| {
                WebError::Manifest(format!("Failed resolving GGUF quant files: {err}"))
            })?;

    let mut out = Vec::with_capacity(selected.model_files.len() + 4);
    let mut seen = BTreeSet::new();

    for sibling in valid_siblings {
        let clean = normalize_sibling_path(&sibling.rfilename);
        if is_top_level_companion_metadata(clean) && seen.insert(clean.to_owned()) {
            out.push(*sibling);
        }
    }

    for model_entry in &selected.model_files {
        if let Some(&matching) = valid_siblings
            .iter()
            .find(|s| normalize_sibling_path(&s.rfilename) == model_entry.path)
            && seen.insert(model_entry.path.clone())
        {
            out.push(matching);
        }
    }

    Ok(out)
}

/// Detect the repository's [`OpfsCheckpointFormat`] and filter `siblings` to the exact set of
/// inference files required in browser OPFS (`L191.B`).
///
/// - **`SafeTensors`**: `config.json`, tokenizer/template JSONs, and `.safetensors` weight shards.
/// - **`Gguf`**: single selected quantization's `.gguf` shard(s) in shard order plus companion
///   tokenizer/config JSONs (skipping `mmproj*` and unselected quant variants).
/// - **`StrataPack`**: lean `MobileLowRam` subset (`model-skeleton.gguf`, `latent_dense_q4.bin`
///   falling back to `latent_dense_q8.bin` only when `q4` is absent, `experts.bin`, `ple-*.gguf`,
///   `labels.bin`, `index.txt`, `native_experts.txt`, `model.json`, `scales/*`, `tokenizer/*` —
///   skipping `dense.bin`, `mtp/*`, `mmproj*`, and `profile.bin`).
///
/// # Errors
/// Returns [`WebError::Manifest`] if no valid supported checkpoint layout is present or if an
/// explicit `:QUANT` tag cannot be resolved.
pub fn filter_browser_repo_siblings<'a>(
    spec: &HfRepoSpec,
    siblings: &'a [HfSiblingEntry],
) -> Result<(OpfsCheckpointFormat, Vec<&'a HfSiblingEntry>)> {
    let valid_siblings: Vec<&'a HfSiblingEntry> = siblings
        .iter()
        .filter(|s| {
            let clean = normalize_sibling_path(&s.rfilename);
            match validate_relative_path(clean) {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!(path = %s.rfilename, error = %err, "Skipping invalid sibling path in browser repo filter");
                    false
                }
            }
        })
        .collect();

    if valid_siblings.is_empty() {
        return Err(WebError::Manifest(format!(
            "No required model files found in HuggingFace repository '{}'",
            spec.repo_id
        )));
    }

    let detected_format = OpfsCheckpointFormat::detect_from_paths(
        valid_siblings
            .iter()
            .map(|s| normalize_sibling_path(&s.rfilename)),
    )?;

    let effective_format = if detected_format == OpfsCheckpointFormat::SafeTensors
        && spec.effective_quant().is_some()
        && valid_siblings
            .iter()
            .any(|s| is_primary_gguf_weight_file(normalize_sibling_path(&s.rfilename)))
    {
        OpfsCheckpointFormat::Gguf
    } else {
        detected_format
    };

    let selected: Vec<&'a HfSiblingEntry> = match effective_format {
        OpfsCheckpointFormat::SafeTensors => valid_siblings
            .into_iter()
            .filter(|s| is_required_model_file(&s.rfilename))
            .collect(),
        OpfsCheckpointFormat::StrataPack => {
            let has_q4 = valid_siblings.iter().any(|s| {
                classify_strata_pack_file(normalize_sibling_path(&s.rfilename))
                    == StrataPackFileRole::LatentDenseQ4
            });
            valid_siblings
                .into_iter()
                .filter(|s| {
                    is_browser_strata_mobile_file(normalize_sibling_path(&s.rfilename), has_q4)
                })
                .collect()
        }
        OpfsCheckpointFormat::Gguf => select_gguf_siblings(spec, &valid_siblings)?,
    };

    if selected.is_empty() {
        return Err(WebError::Manifest(format!(
            "No required model files found in HuggingFace repository '{}'",
            spec.repo_id
        )));
    }

    Ok((effective_format, selected))
}
