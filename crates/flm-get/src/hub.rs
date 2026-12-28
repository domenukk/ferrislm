//! Hugging Face Hub GGUF model resolution and shard selection (`L144.B.1`).
//!
//! Provides quantization-tag matching (e.g. `Q4_K_M`, `Q8_0`, `IQ4_XS`), split shard
//! collection in sorted order, multimodal projector (`mmproj-*.gguf`) pairing,
//! candidate listing on ambiguity, and offline mode enforcement.

use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};

use crate::{
    client::HubClient,
    error::{HubError, Result},
    sidecar::is_draft_method_token,
    types::{HubProvider, HubSource, RepoId, RepoTreeEntry, Revision},
    uri::ModelSourceUri,
};

/// Canonical GGUF quantization tags recognized across llama.cpp, Unsloth dynamic quants, and ferrisLM,
/// ordered by match specificity (longer / `UD-*` / `*_XL` tags before shorter prefixes).
pub const CANONICAL_QUANT_TAGS: &[&str] = &[
    "UD-Q4_K_XL",
    "UD-IQ4_XS",
    "Q2_K_XL",
    "Q3_K_XL",
    "Q4_K_XL",
    "Q5_K_XL",
    "Q6_K_XL",
    "Q8_K_XL",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_S",
    "IQ3_M",
    "IQ4_XS",
    "IQ4_NL",
    "Q2_K_S",
    "Q2_K",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q3_K",
    "Q4_K_S",
    "Q4_K_M",
    "Q4_K",
    "Q5_K_S",
    "Q5_K_M",
    "Q5_K",
    "Q6_K",
    "Q8_K",
    "Q4_0",
    "Q4_1",
    "MXFP4_MOE",
    "MXFP4",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q8_1",
    "TQ1_0",
    "TQ2_0",
    "PTQ1_0",
    "Q2_0",
    "BF16",
    "F16",
    "F32",
];

/// Default preference order when automatically picking a single GGUF quantization from a
/// multi-quant repository (`L190.A`).
pub const DEFAULT_QUANT_PREFERENCE_ORDER: &[&str] = &[
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_XL",
    "Q4_K_S",
    "IQ4_XS",
    "UD-IQ4_XS",
    "IQ4_NL",
    "Q4_0",
    "MXFP4_MOE",
    "MXFP4",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
    "Q3_K_XL",
    "Q3_K_M",
    "Q2_K_XL",
    "Q2_K",
    "Q2_0",
    "BF16",
    "F16",
];

/// Maximum size in bytes for companion metadata/tokenizer files downloaded alongside a selected GGUF quant.
const MAX_COMPANION_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const GGUF_EXTENSION: &str = "gguf";
const GGUF_DOT_SUFFIX_LOWER: &str = ".gguf";
const PATH_SEGMENT_SEP: char = '/';
/// Directories holding draft heads, besides the draft methods of [`crate::sidecar`].
const AUX_GGUF_DIR_SEGMENTS: &[&str] = &["mtp", "draft"];
/// File-name words marking a companion GGUF: a multi-token head or an audio projector.
const AUX_GGUF_FILE_TOKENS: &[&str] = &["mtp", "audioproj"];
const AUX_GGUF_TOKEN_DELIMITERS: &[char] = &['-', '_', '.'];
const UNSLOTH_DYNAMIC_PREFIX: &str = "UD_";
const COMPANION_EXACT_FILENAMES_WS: &str = "config.json generation_config.json tokenizer.json \
    tokenizer_config.json tokenizer.model vocab.json merges.txt special_tokens_map.json \
    added_tokens.json preprocessor_config.json processor_config.json chat_template.jinja \
    chat_template.json chat_template.tmpl.md params readme.md license license.txt license.md \
    notice notice.txt";

/// Result of GGUF model selection from a repository file tree (`L144.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedGguf {
    /// Selected model file entries, sorted in ascending shard order if sharded.
    pub model_files: Vec<RepoTreeEntry>,
    /// Paired sibling multimodal projector entry (`mmproj-*.gguf`), if present.
    pub mmproj_file: Option<RepoTreeEntry>,
    /// Canonical quantization tag that matched (e.g. `Q4_K_M`, `Q8_0`).
    pub quant_tag: String,
}

impl SelectedGguf {
    /// Returns the repository relative paths of all model files.
    #[must_use]
    pub fn file_paths(&self) -> Vec<&str> {
        self.model_files.iter().map(|e| e.path.as_str()).collect()
    }

    /// Returns `true` if the selected model is composed of multiple split shards.
    #[must_use]
    pub const fn is_sharded(&self) -> bool {
        self.model_files.len() > 1
    }

    /// Returns the sum of effective sizes of all model files plus optional mmproj.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        let model_sum: u64 = self
            .model_files
            .iter()
            .map(RepoTreeEntry::effective_size)
            .sum();
        let mmproj_bytes = self
            .mmproj_file
            .as_ref()
            .map_or(0, RepoTreeEntry::effective_size);
        model_sum.saturating_add(mmproj_bytes)
    }

    /// Combines model files and optional mmproj into a single file list.
    #[must_use]
    pub fn all_entries(&self) -> Vec<RepoTreeEntry> {
        let mut entries = self.model_files.clone();
        if let Some(ref mm) = self.mmproj_file {
            entries.push(mm.clone());
        }
        entries
    }
}

/// Formats a concise summary of the resolved GGUF files and projector for logging or display.
#[must_use]
pub fn format_selected_gguf_summary(selected: &SelectedGguf) -> String {
    let mut parts = Vec::new();
    parts.push(format!(
        "Quant: {} ({} file{}, total {} bytes)",
        selected.quant_tag,
        selected.model_files.len(),
        if selected.is_sharded() {
            "s (sharded)"
        } else {
            ""
        },
        selected.total_bytes()
    ));
    for path in selected.file_paths() {
        parts.push(format!("  - model: {path}"));
    }
    if let Some(ref mm) = selected.mmproj_file {
        parts.push(format!("  - mmproj: {}", mm.path));
    }
    parts.join("\n")
}

/// Collects all download entries for the selected model and optional mmproj.
#[must_use]
pub fn collect_download_entries(selected: &SelectedGguf) -> Vec<RepoTreeEntry> {
    selected.all_entries()
}

/// Returns `true` if the relative path ends with the `.gguf` extension (case-insensitive).
#[must_use]
pub fn is_gguf_file(path: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(GGUF_EXTENSION))
}

/// Returns `true` if the relative path is a multimodal projector file (`mmproj-*.gguf` or `*-mmproj-*.gguf`).
#[must_use]
pub fn is_mmproj_file(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let lower = file_name.to_ascii_lowercase();
    is_gguf_file(&lower)
        && (lower.starts_with("mmproj-")
            || lower.starts_with("mmproj_")
            || lower.starts_with("mmproj.")
            || lower == "mmproj.gguf"
            || lower.contains("-mmproj-")
            || lower.contains("_mmproj_")
            || lower.contains(".mmproj.")
            || lower.contains("-mmproj.")
            || lower.contains("_mmproj."))
}

/// Returns `true` if `path` names a companion GGUF rather than primary model weights: a
/// speculative-decoding head (`mtp`, `draft`, `dflash*`, `dspark*`, `dspine*`, `eagle3`) or an
/// audio projector (`audioproj`).
#[must_use]
pub fn is_auxiliary_gguf_sidecar(path: &str) -> bool {
    let trimmed = path.trim().trim_start_matches("./").trim_start_matches('/');
    if !is_gguf_file(trimmed) {
        return false;
    }
    let lower_path = trimmed.to_ascii_lowercase();
    let (dir_part, file_name) = match lower_path.rsplit_once(PATH_SEGMENT_SEP) {
        Some((dir, name)) => (Some(dir), name),
        None => (None, lower_path.as_str()),
    };
    if let Some(dir) = dir_part
        && dir.split(PATH_SEGMENT_SEP).any(|segment| {
            AUX_GGUF_DIR_SEGMENTS.contains(&segment) || is_draft_method_token(segment)
        })
    {
        return true;
    }
    let stem = file_name
        .strip_suffix(GGUF_DOT_SUFFIX_LOWER)
        .unwrap_or(file_name);
    let clean_stem = strip_shard_suffix(stem);
    clean_stem
        .split(AUX_GGUF_TOKEN_DELIMITERS)
        .any(|token| AUX_GGUF_FILE_TOKENS.contains(&token) || is_draft_method_token(token))
}

/// Strips common shard suffixes like `-00001-of-00004` or `.00001-of-00004` from a file stem.
#[must_use]
pub fn strip_shard_suffix(stem: &str) -> &str {
    if let Some(pos) = stem
        .find("-of-")
        .or_else(|| stem.find(".of."))
        .or_else(|| stem.find("_of_"))
    {
        let prefix = stem.get(..pos).unwrap_or("");
        let digits_len = prefix
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .count();
        if digits_len > 0 {
            let cut_idx = prefix.len().saturating_sub(digits_len);
            let before_digits = prefix.get(..cut_idx).unwrap_or("");
            return before_digits.trim_end_matches(['-', '.', '_']);
        }
    }

    if let Some((before_last_dash, last_token)) = stem.rsplit_once('-')
        && last_token.len() >= 4
        && last_token.chars().all(|c| c.is_ascii_digit())
    {
        return before_last_dash.trim_end_matches(['-', '.', '_']);
    }

    stem
}

/// Extracts the 1-based shard index from a sharded GGUF file path, if present.
#[must_use]
pub fn extract_shard_index(path: &str) -> Option<usize> {
    let file_name = path.rsplit('/').next().unwrap_or(path);

    if let Some(pos) = file_name
        .find("-of-")
        .or_else(|| file_name.find(".of."))
        .or_else(|| file_name.find("_of_"))
    {
        let prefix = file_name.get(..pos).unwrap_or("");
        let digits: String = prefix
            .chars()
            .rev()
            .take_while(char::is_ascii_digit)
            .collect();
        if !digits.is_empty() {
            let reversed: String = digits.chars().rev().collect();
            match reversed.parse::<usize>() {
                Ok(idx) => return Some(idx),
                Err(err) => {
                    tracing::debug!(error = %err, reversed = %reversed, "Failed parsing shard digits as usize");
                }
            }
        }
    }

    let stem = file_name
        .strip_suffix(".gguf")
        .or_else(|| file_name.strip_suffix(".GGUF"))
        .unwrap_or(file_name);

    if let Some((_, last_token)) = stem.rsplit_once('-')
        && last_token.len() >= 4
        && last_token.chars().all(|c| c.is_ascii_digit())
    {
        match last_token.parse::<usize>() {
            Ok(idx) => return Some(idx),
            Err(err) => {
                tracing::debug!(error = %err, last_token = %last_token, "Failed parsing trailing token as shard usize");
            }
        }
    }

    None
}

/// Extracts the quantization tag from a GGUF file path (e.g. `llama-2-7b.Q4_K_M.gguf` -> `Q4_K_M`).
#[must_use]
pub fn extract_quant_tag(path: &str) -> Option<String> {
    if !is_gguf_file(path) || is_mmproj_file(path) || is_auxiliary_gguf_sidecar(path) {
        return None;
    }
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let stem = file_name
        .strip_suffix(".gguf")
        .or_else(|| file_name.strip_suffix(".GGUF"))
        .unwrap_or(file_name);

    let clean_stem = strip_shard_suffix(stem);
    let normalized = clean_stem.to_ascii_uppercase().replace('-', "_");

    for &tag in CANONICAL_QUANT_TAGS {
        let normalized_tag = tag.replace('-', "_");
        if !tag.starts_with("UD-") {
            let ud_variant = format!("{UNSLOTH_DYNAMIC_PREFIX}{normalized_tag}");
            if token_matches_delimited(&normalized, &ud_variant) {
                return Some(format!("UD-{tag}"));
            }
        }
        if token_matches_delimited(&normalized, &normalized_tag) {
            return Some(tag.to_owned());
        }
    }

    None
}

fn token_matches_delimited(haystack: &str, tag: &str) -> bool {
    if tag.is_empty() {
        return false;
    }
    let mut search_from = 0;
    while let Some(tail) = haystack.get(search_from..) {
        let Some(pos) = tail.find(tag) else {
            break;
        };
        let absolute_pos = search_from + pos;
        let before_ok = if absolute_pos == 0 {
            true
        } else {
            let prev = haystack
                .as_bytes()
                .get(absolute_pos - 1)
                .copied()
                .unwrap_or(b' ');
            !prev.is_ascii_alphanumeric()
        };

        let after_idx = absolute_pos + tag.len();
        let after_ok = if after_idx >= haystack.len() {
            true
        } else {
            let next = haystack.as_bytes().get(after_idx).copied().unwrap_or(b' ');
            !next.is_ascii_alphanumeric()
        };

        if before_ok && after_ok {
            return true;
        }

        search_from = absolute_pos + tag.len().max(1);
    }
    false
}

/// Selects GGUF model files matching `requested_quant` from a repository file tree.
///
/// If multiple split shards are present, returns all shards in sorted order.
/// If a sibling `mmproj-*.gguf` exists, pairs it into [`SelectedGguf`].
/// If the tag matches zero or multiple different quantizations, returns [`HubError::AmbiguousQuantTag`].
///
/// # Errors
/// Returns [`HubError::AmbiguousQuantTag`] when resolution fails or is ambiguous.
pub fn select_gguf_candidates(
    entries: &[RepoTreeEntry],
    repo_id: &RepoId,
    requested_quant: Option<&str>,
) -> Result<SelectedGguf> {
    let mut all_gguf_names = Vec::new();
    let mut quant_to_files: BTreeMap<String, Vec<RepoTreeEntry>> = BTreeMap::new();
    let mut mmproj_candidates: Vec<RepoTreeEntry> = Vec::new();

    for entry in entries {
        if !is_gguf_file(&entry.path) {
            continue;
        }
        if is_mmproj_file(&entry.path) {
            mmproj_candidates.push(entry.clone());
            continue;
        }
        if is_auxiliary_gguf_sidecar(&entry.path) {
            continue;
        }

        all_gguf_names.push(entry.path.clone());
        let quant =
            extract_quant_tag(&entry.path).unwrap_or_else(|| fallback_quant_tag(&entry.path));
        quant_to_files.entry(quant).or_default().push(entry.clone());
    }

    all_gguf_names.sort();

    if quant_to_files.is_empty() {
        return Err(HubError::AmbiguousQuantTag {
            tag: requested_quant.unwrap_or("").to_owned(),
            repo: repo_id.to_string(),
            candidates: all_gguf_names,
        });
    }

    let mmproj_file = if mmproj_candidates.is_empty() {
        None
    } else {
        mmproj_candidates.sort_by(|a, b| a.path.cmp(&b.path));
        mmproj_candidates.into_iter().next()
    };

    let target_quant_tag =
        resolve_target_quant_tag(requested_quant, &quant_to_files, repo_id, &all_gguf_names)?;

    let mut model_files = Vec::new();
    if let Some(files) = quant_to_files.remove(&target_quant_tag) {
        model_files.extend(files);
    }
    model_files.sort_by(|a, b| {
        let idx_a = extract_shard_index(&a.path);
        let idx_b = extract_shard_index(&b.path);
        match (idx_a, idx_b) {
            (Some(ia), Some(ib)) => ia.cmp(&ib).then_with(|| a.path.cmp(&b.path)),
            _ => a.path.cmp(&b.path),
        }
    });

    let selected = SelectedGguf {
        model_files,
        mmproj_file,
        quant_tag: target_quant_tag,
    };
    tracing::debug!(
        quant = %selected.quant_tag,
        files_count = selected.model_files.len(),
        sharded = selected.is_sharded(),
        total_bytes = selected.total_bytes(),
        "Resolved GGUF candidate files"
    );
    Ok(selected)
}

fn resolve_target_quant_tag(
    requested_quant: Option<&str>,
    quant_to_files: &BTreeMap<String, Vec<RepoTreeEntry>>,
    repo_id: &RepoId,
    all_gguf_names: &[String],
) -> Result<String> {
    match requested_quant {
        Some(raw) if !raw.trim().is_empty() => {
            let norm_target = raw.trim().to_ascii_uppercase().replace('-', "_");
            let mut matches: Vec<String> = Vec::new();
            for key in quant_to_files.keys() {
                let norm_k = key.to_ascii_uppercase().replace('-', "_");
                if norm_k == norm_target {
                    matches.push(key.clone());
                }
            }

            if matches.is_empty() {
                for key in quant_to_files.keys() {
                    let norm_k = key.to_ascii_uppercase().replace('-', "_");
                    if norm_k.contains(&norm_target) || norm_target.contains(&norm_k) {
                        matches.push(key.clone());
                    }
                }
            }

            if matches.len() == 1 {
                Ok(matches.remove(0))
            } else {
                Err(HubError::AmbiguousQuantTag {
                    tag: raw.to_owned(),
                    repo: repo_id.to_string(),
                    candidates: all_gguf_names.to_vec(),
                })
            }
        }
        _ => {
            if quant_to_files.len() == 1
                && let Some(first_key) = quant_to_files.keys().next()
            {
                Ok(first_key.clone())
            } else {
                Err(HubError::AmbiguousQuantTag {
                    tag: String::new(),
                    repo: repo_id.to_string(),
                    candidates: all_gguf_names.to_vec(),
                })
            }
        }
    }
}

/// Resolves GGUF files and sibling mmproj for a repository on Hugging Face Hub (`L144.B.1`).
///
/// In offline mode (`client.config().offline == true`), returns [`HubError::Offline`] immediately
/// without creating any network sockets.
///
/// # Errors
/// Returns [`HubError::Offline`], [`HubError::AmbiguousQuantTag`], or network/API errors.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
    )
)]
pub async fn resolve_hf_quant(
    client: &HubClient,
    repo_id: &RepoId,
    quant: Option<&str>,
    revision: Option<&str>,
) -> Result<SelectedGguf> {
    if client.config().offline {
        let base = client
            .config()
            .endpoint_override
            .clone()
            .unwrap_or_else(|| "https://huggingface.co".to_owned());
        return Err(HubError::Offline {
            url: format!("{base}/{repo_id}"),
            reason: "offline airplane mode is active".to_owned(),
        });
    }

    let rev = match revision {
        Some(r) => Revision::new(r)?,
        None => Revision::default(),
    };

    let source = HubSource::new(HubProvider::default(), repo_id.clone(), rev);
    let entries = client.list_repo_files(&source).await?;
    let selected = select_gguf_candidates(&entries, repo_id, quant)?;
    tracing::debug!("{}", format_selected_gguf_summary(&selected));
    Ok(selected)
}

/// Resolves GGUF files from a universal [`ModelSourceUri`] (`L144.B.1`).
///
/// # Errors
/// Returns [`HubError::AmbiguousQuantTag`], [`HubError::Offline`], or [`HubError::InvalidUrl`].
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
    )
)]
pub async fn resolve_model_source_uri(
    client: &HubClient,
    uri: &ModelSourceUri,
) -> Result<SelectedGguf> {
    if uri.is_hf() {
        let repo_id = uri.repo_id().ok_or_else(|| HubError::InvalidRepoId {
            input: uri.to_string(),
            reason: "missing repo_id in hf URI",
        })?;
        resolve_hf_quant(client, repo_id, uri.quant(), uri.revision()).await
    } else if uri.is_ollama() {
        crate::ollama::resolve_ollama_model_source(client, uri).await
    } else if uri.is_local() {
        let path_str = match uri.local_path() {
            Some(p) => p.to_string_lossy().to_string(),
            None => String::new(),
        };
        let entry = RepoTreeEntry {
            entry_type: crate::types::TreeEntryType::File,
            oid: String::new(),
            size: 0,
            path: path_str,
            lfs: None,
        };
        Ok(SelectedGguf {
            model_files: vec![entry],
            mmproj_file: None,
            quant_tag: "LOCAL".to_owned(),
        })
    } else {
        Err(HubError::InvalidUrl {
            url: uri.to_string(),
            reason: "unrecognized model source URI scheme",
        })
    }
}

/// Resolves GGUF files from a raw URI string (`hf://...`, `ollama://...`, or local path) (`L144.B.1`).
///
/// # Errors
/// Returns [`HubError`] if URI parsing or resolution fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
    )
)]
pub async fn resolve_model_uri_str(client: &HubClient, uri_str: &str) -> Result<SelectedGguf> {
    let uri = ModelSourceUri::parse(uri_str)?;
    resolve_model_source_uri(client, &uri).await
}

fn fallback_quant_tag(path: &str) -> String {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let stem = file_name
        .strip_suffix(".gguf")
        .or_else(|| file_name.strip_suffix(".GGUF"))
        .unwrap_or(file_name);
    let stripped = strip_shard_suffix(stem);
    if stripped.is_empty() {
        stem.to_ascii_uppercase()
    } else {
        stripped.to_ascii_uppercase()
    }
}

/// Recommends the best single GGUF quantization tag from a list of repository file paths
/// using [`DEFAULT_QUANT_PREFERENCE_ORDER`] (`L190.A`).
#[must_use]
pub fn recommend_gguf_quant_from_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    let mut available: BTreeMap<String, String> = BTreeMap::new();
    for path in paths {
        if !is_gguf_file(path) || is_mmproj_file(path) || is_auxiliary_gguf_sidecar(path) {
            continue;
        }
        let tag = extract_quant_tag(path).unwrap_or_else(|| fallback_quant_tag(path));
        let norm = tag.to_ascii_uppercase().replace('-', "_");
        available.entry(norm).or_insert(tag);
    }
    for &preferred in DEFAULT_QUANT_PREFERENCE_ORDER {
        let pref_norm = preferred.to_ascii_uppercase().replace('-', "_");
        if let Some(found) = available.get(&pref_norm) {
            return Some(found.clone());
        }
    }
    available.into_values().next()
}

/// Selects GGUF model files matching `requested_quant`, or automatically picks the best default
/// quantization via [`DEFAULT_QUANT_PREFERENCE_ORDER`] when `requested_quant` is `None` (`L190.A`).
///
/// # Errors
/// Returns [`HubError::AmbiguousQuantTag`] when no GGUF files exist or an explicit tag is invalid/ambiguous.
pub fn select_gguf_candidates_or_default(
    entries: &[RepoTreeEntry],
    repo_id: &RepoId,
    requested_quant: Option<&str>,
) -> Result<SelectedGguf> {
    if let Some(raw) = requested_quant
        && !raw.trim().is_empty()
    {
        return select_gguf_candidates(entries, repo_id, Some(raw));
    }
    match select_gguf_candidates(entries, repo_id, None) {
        Ok(selected) => Ok(selected),
        Err(HubError::AmbiguousQuantTag { .. }) => {
            let paths = entries.iter().map(|entry| entry.path.as_str());
            match recommend_gguf_quant_from_paths(paths) {
                Some(best_tag) => select_gguf_candidates(entries, repo_id, Some(&best_tag)),
                None => select_gguf_candidates(entries, repo_id, None),
            }
        }
        Err(err) => Err(err),
    }
}

/// Returns `true` when `entries` represents a GGUF-only model repository (at least one primary
/// non-mmproj `.gguf` file, zero `.safetensors` files, and not a `strata` pack).
#[must_use]
pub fn is_gguf_only_repo_tree(entries: &[RepoTreeEntry]) -> bool {
    crate::strata_pack::CheckpointPackKind::from_repo_tree(entries)
        == Some(crate::strata_pack::CheckpointPackKind::Gguf)
}

fn is_companion_gguf_metadata_entry(entry: &RepoTreeEntry) -> bool {
    if is_gguf_file(&entry.path) || entry.effective_size() > MAX_COMPANION_METADATA_BYTES {
        return false;
    }
    let file_name = entry.path.rsplit('/').next().unwrap_or(&entry.path);
    if file_name.starts_with('.') {
        return false;
    }
    let lower = file_name.to_ascii_lowercase();
    COMPANION_EXACT_FILENAMES_WS
        .split_ascii_whitespace()
        .any(|name| name == lower)
        || Path::new(&lower)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| matches!(ext, "jinja" | "tmpl"))
}

pub(crate) fn collect_gguf_entries_filtered(
    all_entries: &[RepoTreeEntry],
    selected: &SelectedGguf,
    include_embed_companions: bool,
) -> Vec<RepoTreeEntry> {
    let mut download_list: Vec<RepoTreeEntry> = Vec::new();
    for entry in all_entries
        .iter()
        .filter(|e| {
            let fname = e.path.rsplit('/').next().unwrap_or(&e.path);
            is_companion_gguf_metadata_entry(e)
                && (include_embed_companions
                    || !crate::shard_filter::is_embed_companion_filename(fname))
        })
        .cloned()
        .chain(selected.all_entries())
    {
        if !download_list
            .iter()
            .any(|existing| existing.path == entry.path)
        {
            download_list.push(entry);
        }
    }
    download_list
}

/// Builds the file list to download for a selected GGUF quantization (`L190.A`).
///
/// Includes the selected quant shard(s), optional paired `mmproj-*.gguf`, and small companion
/// metadata/tokenizer files — never unselected `*.gguf` files.
#[must_use]
pub fn collect_gguf_repo_download_entries(
    all_entries: &[RepoTreeEntry],
    selected: &SelectedGguf,
) -> Vec<RepoTreeEntry> {
    collect_gguf_entries_filtered(all_entries, selected, true)
}

/// Splits an optional `:QUANT` suffix from a Hugging Face source string (`hf://org/repo:Q4_K_M`,
/// `org/repo:Q4_K_M`, URL, or alias) (`L190.A`).
///
/// # Errors
/// Returns [`HubError`] if the underlying repository source or URI is malformed.
pub fn split_hf_source_and_quant(raw: &str) -> Result<(HubSource, Option<String>)> {
    let trimmed = raw.trim();
    if trimmed.starts_with("hf://") {
        let uri = ModelSourceUri::parse(trimmed)?;
        return Ok((HubSource::parse(trimmed)?, uri.quant().map(str::to_owned)));
    }
    if !trimmed.starts_with("http://")
        && !trimmed.starts_with("https://")
        && !trimmed.starts_with("ollama://")
        && let Some((repo_part, quant_part)) = trimmed.split_once(':')
        && repo_part.contains('/')
        && !quant_part.contains('/')
    {
        let quant_trimmed = quant_part.trim();
        let quant = (!quant_trimmed.is_empty()).then(|| quant_trimmed.to_owned());
        return Ok((HubSource::parse(repo_part)?, quant));
    }
    Ok((HubSource::parse(trimmed)?, None))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct RepoDownloadTarget<'a> {
    pub(crate) models_dir: &'a Path,
    pub(crate) folder_override: Option<&'a str>,
}

pub use crate::strata_pack::{GgufHeaderSummary, inspect_gguf_header_summary};

#[cfg(test)]
mod tests {
    use super::{
        extract_quant_tag, is_auxiliary_gguf_sidecar, recommend_gguf_quant_from_paths,
        select_gguf_candidates_or_default,
    };
    use crate::types::{RepoId, RepoTreeEntry, TreeEntryType};

    const TERNARY_BONSAI_PRIMARY_BYTES: u64 = 7_673_194_848;
    const TERNARY_BONSAI_MTP_BYTES: u64 = 7_910_000_000;
    const QWEN4_UD_SHARD1_BYTES: u64 = 24_720_000_000;
    const QWEN4_UD_SHARD2_BYTES: u64 = 11_520_000_000;
    const QWEN4_Q8_SHARD1_BYTES: u64 = 25_000_000_000;
    const QWEN4_DFLASH_BYTES: u64 = 1_500_000_000;

    fn make_gguf_entry(path: &str, size: u64) -> RepoTreeEntry {
        RepoTreeEntry {
            entry_type: TreeEntryType::File,
            oid: String::new(),
            size,
            path: path.to_owned(),
            lfs: None,
        }
    }

    #[test]
    fn test_is_auxiliary_gguf_sidecar_filters_mtp_and_dflash_sidecars() {
        for sidecar in [
            "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0_MTP.GGUF",
            "Ternary-Bonsai-2.5-27B-Q2_0-mtp-00001-of-00002.gguf",
            "Qwen4-35B-A3B-mtp-Q4_K_M.gguf",
            "Qwen4-35B-A3B_mtp_Q4_K_M.gguf",
            "Qwen4-35B-A3B.mtp.Q4_K_M.gguf",
            "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
            "mtp_draft.gguf",
            "mtp/head0.gguf",
            "MTP/dflash-Qwen4-35B-A3B-BF16.gguf",
            "./MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            "dflash/Qwen4-35B-A3B-Q4_K_M.gguf",
            "speculative/dflash/head0.gguf",
            "draft/Qwen4-0.5B-Q4_K_M.gguf",
            "aux/draft/head0.gguf",
            "dflash-Qwen4-35B-A3B-BF16.gguf",
            "dflash_draft.gguf",
            "Qwen4-35B-A3B-dflash-Q4_K_M.gguf",
            "Qwen4-35B-A3B_dflash_Q4_K_M.gguf",
            "Inkling-2-Mini-DFlash2-Q4_K_M.gguf",
            "dflash2_head.gguf",
            "Qwen4-35B-dspark-Q4_K_M.gguf",
            "Qwen4-35B-dspark2-BF16.gguf",
            "Qwen3-8B-EAGLE3-Q4_K_M.gguf",
            "eagle3_head.gguf",
            "Qwen4-35B-A3B-DSpine2-b8.gguf",
            "dspine_head.gguf",
            "dspine2/Qwen4-35B-A3B-Q4_K_M.gguf",
            "audioproj-Model-BF16.gguf",
            "Model-audioproj-F16.gguf",
        ] {
            assert!(
                is_auxiliary_gguf_sidecar(sidecar),
                "expected '{sidecar}' to be classified as auxiliary GGUF sidecar"
            );
            assert_eq!(
                extract_quant_tag(sidecar),
                None,
                "auxiliary sidecar '{sidecar}' must not yield a primary quant tag"
            );
        }

        for primary_or_other in [
            "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "Qwen3-Prompt-4B-Q4_K_M.gguf",
            "SMTP-Router-7B-Q4_K_M.gguf",
            "Eagle-7B-Q4_K_M.gguf",
            "Spark-8B-Q4_K_M.gguf",
            "Flash-3-8B-Q4_K_M.gguf",
            "Drafting-Assistant-4B-Q4_K_M.gguf",
            "mtp/dense.bin",
            "README.md",
        ] {
            assert!(
                !is_auxiliary_gguf_sidecar(primary_or_other),
                "expected '{primary_or_other}' NOT to be classified as auxiliary GGUF sidecar"
            );
        }
    }

    #[test]
    fn test_select_gguf_candidates_or_default_excludes_ternary_bonsai_mtp_sidecar() {
        let entries = vec![
            make_gguf_entry(
                "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
                TERNARY_BONSAI_PRIMARY_BYTES,
            ),
            make_gguf_entry(
                "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
                TERNARY_BONSAI_MTP_BYTES,
            ),
        ];
        assert_eq!(
            recommend_gguf_quant_from_paths(entries.iter().map(|e| e.path.as_str())).as_deref(),
            Some("Q2_0")
        );

        let repo_id = RepoId::new("prism-ml", "Ternary-Bonsai-2.5-27B-GGUF").expect("valid repo");
        let selected = select_gguf_candidates_or_default(&entries, &repo_id, None)
            .expect("select Ternary-Bonsai primary Q2_0 GGUF");
        assert_eq!(selected.quant_tag, "Q2_0");
        assert_eq!(
            selected.file_paths(),
            vec!["Ternary-Bonsai-2.5-27B-Q2_0.gguf"]
        );
        assert_eq!(selected.total_bytes(), TERNARY_BONSAI_PRIMARY_BYTES);
    }

    #[test]
    fn test_select_gguf_candidates_or_default_sharded_qwen4_skips_mtp_dflash() {
        let entries = vec![
            make_gguf_entry(
                "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                QWEN4_UD_SHARD2_BYTES,
            ),
            make_gguf_entry(
                "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                QWEN4_UD_SHARD1_BYTES,
            ),
            make_gguf_entry(
                "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                QWEN4_Q8_SHARD1_BYTES,
            ),
            make_gguf_entry("MTP/dflash-Qwen4-35B-A3B-BF16.gguf", QWEN4_DFLASH_BYTES),
            make_gguf_entry("Qwen4-35B-A3B-UD-Q4_K_XL-mtp.gguf", QWEN4_DFLASH_BYTES),
        ];
        assert_eq!(
            recommend_gguf_quant_from_paths(entries.iter().map(|e| e.path.as_str())).as_deref(),
            Some("UD-Q4_K_XL")
        );

        let repo_id = RepoId::new("unsloth", "Qwen4-35B-A3B-GGUF").expect("valid repo");
        let selected = select_gguf_candidates_or_default(&entries, &repo_id, None)
            .expect("select sharded Qwen4 UD-Q4_K_XL");
        assert_eq!(selected.quant_tag, "UD-Q4_K_XL");
        assert_eq!(
            selected.file_paths(),
            vec![
                "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            ]
        );
        assert_eq!(
            selected.total_bytes(),
            QWEN4_UD_SHARD1_BYTES + QWEN4_UD_SHARD2_BYTES
        );
    }
}
