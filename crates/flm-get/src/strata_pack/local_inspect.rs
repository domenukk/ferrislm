//! Local Strata pack directory inspection, required-file verification, and geometry extraction (`L191.A`).

use std::{fs::File, io::Read, path::Path};

use serde::{Deserialize, Serialize};

use super::{
    F32_EXT, GGUF_EXT, MMPROJ_PREFIX, STRATA_FILE_DENSE_BIN, STRATA_FILE_EXPERTS_BIN,
    STRATA_FILE_INDEX_TXT, STRATA_FILE_LABELS_BIN, STRATA_FILE_LATENT_DENSE_Q4,
    STRATA_FILE_LATENT_DENSE_Q8, STRATA_FILE_MODEL_JSON, STRATA_FILE_NATIVE_EXPERTS_TXT,
    STRATA_FILE_PLE_FP8_GGUF, STRATA_FILE_SKELETON_GGUF, STRATA_PLE_PREFIX, StrataPackExpertBuild,
    infer_strata_expert_build, inspect_gguf_header_summary,
};
use crate::constants::PART_SUFFIX;

const FILE_TOKENIZER_JSON: &str = "tokenizer.json";
const FILE_VOCAB_JSON: &str = "vocab.json";
const DIR_SCALES: &str = "scales";
const DIR_TOKENIZER: &str = "tokenizer";
const DIR_MTP: &str = "mtp";
const NATIVE_EXPERTS_HEADER_PREFIX: &str = "# strata native experts";
const PACK_INDEX_HEADER_PREFIX: &str = "# strata pack index";
const GGML_TYPE_Q3_K: u32 = 11;
const GGML_TYPE_NVFP4: u32 = 40;
const Q4_0_BLOCK_BYTES: u64 = 18;
const Q8_0_BLOCK_BYTES: u64 = 34;
const Q_BLOCK_ELEMS: u64 = 32;

fn u64_to_usize_opt(v: u64) -> Option<usize> {
    match usize::try_from(v) {
        Ok(out) => Some(out),
        Err(err) => {
            tracing::trace!(value = v, error = %err, "u64 value exceeded usize range");
            None
        }
    }
}

fn u64_to_u32_opt(v: u64) -> Option<u32> {
    match u32::try_from(v) {
        Ok(out) => Some(out),
        Err(err) => {
            tracing::trace!(value = v, error = %err, "u64 value exceeded u32 range");
            None
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct StrataModelJsonProbe {
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    params: Option<serde_json::Value>,
    #[serde(default)]
    active_params: Option<serde_json::Value>,
    #[serde(default)]
    layers: Option<usize>,
    #[serde(default)]
    experts: Option<usize>,
    #[serde(default)]
    experts_per_token: Option<serde_json::Value>,
    #[serde(default)]
    latent_dim: Option<u32>,
    #[serde(default)]
    context: Option<usize>,
    #[serde(default)]
    build: Option<String>,
    #[serde(default)]
    pack_format: Option<String>,
    #[serde(default)]
    exe: Option<String>,
    #[serde(default)]
    format_version: Option<u32>,
}

/// Summary produced by [`inspect_local_strata_pack`] for a local Strata pack directory (`L189.A`, `L191.A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataPackManifestSummary {
    /// Model identifier from `model.json` when present.
    pub model_name: Option<String>,
    /// High-level architecture label from `model.json` or `model-skeleton.gguf`.
    pub architecture: Option<String>,
    /// Skeleton GGUF `general.architecture` string when `model-skeleton.gguf` has a valid GGUF header.
    pub skeleton_architecture: Option<String>,
    /// Detected expert quantization format (`Q3K` or `Nvfp4`).
    pub expert_build: StrataPackExpertBuild,
    /// Latent expert input/output dimension when declared in `model.json` or `native_experts.txt`.
    pub latent_dim: Option<u32>,
    /// Transformer layer count extracted from `model-skeleton.gguf`, `model.json`, or `native_experts.txt`.
    pub layers: Option<usize>,
    /// Maximum context length in tokens extracted from `model-skeleton.gguf` or `model.json`.
    pub max_context: Option<usize>,
    /// Total parameter count extracted structurally from skeleton + expert + PLE geometry or `model.json`.
    pub params_total: Option<u64>,
    /// Active parameter count per token extracted structurally from skeleton + active expert geometry or `model.json`.
    pub params_active: Option<u64>,
    /// Routed expert count per layer (`E`).
    pub n_experts: Option<usize>,
    /// Active routed experts per token (`K`).
    pub n_experts_active: Option<usize>,
    /// Whether `latent_dense_q8.bin` is present and non-empty on disk.
    pub has_latent_dense_q8: bool,
    /// Whether `latent_dense_q4.bin` is present and non-empty on disk.
    pub has_latent_dense_q4: bool,
    /// Whether optional `dense.bin` is present and non-empty on disk.
    pub has_dense_bin: bool,
    /// Whether optional `mtp/` draft weights are present on disk.
    pub has_mtp: bool,
    /// Whether optional `mmproj*.gguf` vision projector is present on disk.
    pub has_mmproj: bool,
    /// List of missing/empty required file paths or incomplete `.part` shards (empty iff runnable).
    pub missing_required: Vec<String>,
    /// Total byte footprint across all regular pack files in the directory and its subdirectories.
    pub total_bytes: u64,
}

impl StrataPackManifestSummary {
    /// Returns `true` iff all required Strata core files are present, non-empty, and zero `.part` files remain.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.missing_required.is_empty()
    }
}

pub(super) fn has_ferrislm_native_model_json(dir: &Path) -> bool {
    let model_json = dir.join(STRATA_FILE_MODEL_JSON);
    if !model_json.is_file() {
        return false;
    }
    match std::fs::read(&model_json) {
        Ok(bytes) => match serde_json::from_slice::<StrataModelJsonProbe>(&bytes) {
            Ok(probe) => probe.format_version.is_some(),
            Err(err) => {
                tracing::debug!(path = %model_json.display(), error = %err, "invalid model.json");
                false
            }
        },
        Err(err) => {
            tracing::debug!(path = %model_json.display(), error = %err, "unreadable model.json");
            false
        }
    }
}

fn read_strata_model_json_probe(dir: &Path) -> Option<StrataModelJsonProbe> {
    let bytes = match std::fs::read(dir.join(STRATA_FILE_MODEL_JSON)) {
        Ok(b) => b,
        Err(_err) => return None,
    };
    match serde_json::from_slice::<StrataModelJsonProbe>(&bytes) {
        Ok(probe) if probe.format_version.is_none() => Some(probe),
        _ => None,
    }
}

fn file_starts_with_ascii(path: &Path, prefix: &str) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let want = prefix.len().min(buf.len());
    let Some(dst) = buf.get_mut(..want) else {
        return false;
    };
    match file.read_exact(dst) {
        Ok(()) => dst == prefix.as_bytes(),
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "short read during header prefix check");
            false
        }
    }
}

/// Returns `true` if `dir` is a local Strata pack directory (complete or partially downloaded, `L189.A`, `L191.A`).
#[must_use]
pub fn is_strata_pack_dir(dir: &Path) -> bool {
    if !dir.is_dir() || has_ferrislm_native_model_json(dir) {
        return false;
    }
    if dir.join(STRATA_FILE_SKELETON_GGUF).is_file()
        || dir.join(STRATA_FILE_NATIVE_EXPERTS_TXT).is_file()
        || dir
            .join(format!("{STRATA_FILE_SKELETON_GGUF}{PART_SUFFIX}"))
            .is_file()
        || dir
            .join(format!("{STRATA_FILE_NATIVE_EXPERTS_TXT}{PART_SUFFIX}"))
            .is_file()
        || file_starts_with_ascii(&dir.join(STRATA_FILE_INDEX_TXT), PACK_INDEX_HEADER_PREFIX)
    {
        return true;
    }
    read_strata_model_json_probe(dir).is_some_and(|p| {
        p.pack_format
            .as_deref()
            .is_some_and(|fmt| fmt.to_ascii_lowercase().contains("strata"))
            || p.exe
                .as_deref()
                .is_some_and(|exe| exe.eq_ignore_ascii_case("strata"))
    })
}

fn nonempty_file_size(path: &Path) -> Option<u64> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => Some(meta.len()),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct NativeExpertsScan {
    latent_dim: Option<u32>,
    expert_ff: Option<usize>,
    n_experts: Option<usize>,
    layers: Option<usize>,
    build: Option<StrataPackExpertBuild>,
}

fn parse_header_tag_u64(header: &str, marker: &str) -> Option<u64> {
    let idx = header.find(marker)?;
    let tail = header.get(idx + marker.len()..)?;
    let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
    match digits.parse::<u64>() {
        Ok(v) if v > 0 => Some(v),
        _ => None,
    }
}

fn scan_native_experts_txt(text: &str, experts_bin_bytes: Option<u64>) -> NativeExpertsScan {
    let mut latent_dim = None;
    let mut expert_ff = None;
    let mut header_n_experts = None;
    let mut header_build = None;
    let mut row_build = None;
    let mut row_count = 0usize;
    let mut row0_off_blob: Option<(u64, u64)> = None;
    let mut row1_off: Option<u64> = None;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if line.starts_with(NATIVE_EXPERTS_HEADER_PREFIX) {
                header_build = Some(infer_strata_expert_build(line));
                latent_dim = parse_header_tag_u64(line, "expert_embd ").and_then(u64_to_u32_opt);
                expert_ff = parse_header_tag_u64(line, "expert_ff ").and_then(u64_to_usize_opt);
                header_n_experts =
                    parse_header_tag_u64(line, "n_expert ").and_then(u64_to_usize_opt);
            }
            continue;
        }
        let mut cols = line.split_whitespace();
        let (Some(_l), Some(gu_s), Some(dn_s), Some(off_s), Some(blob_s)) = (
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
        ) else {
            continue;
        };
        if let (Ok(gu), Ok(dn), Ok(off), Ok(blob)) = (
            gu_s.parse::<u32>(),
            dn_s.parse::<u32>(),
            off_s.parse::<u64>(),
            blob_s.parse::<u64>(),
        ) {
            if gu == GGML_TYPE_NVFP4 || dn == GGML_TYPE_NVFP4 {
                row_build = Some(StrataPackExpertBuild::Nvfp4);
            } else if gu == GGML_TYPE_Q3_K {
                row_build = Some(StrataPackExpertBuild::Q3K);
            }
            if row_count == 0 && blob > 0 {
                row0_off_blob = Some((off, blob));
            } else if row_count == 1 {
                row1_off = Some(off);
            }
            row_count = row_count.saturating_add(1);
        }
    }

    let inferred_n_experts = header_n_experts.or_else(|| {
        let (off0, blob0) = row0_off_blob?;
        if let Some(off1) = row1_off
            && off1 > off0
        {
            let span = off1 - off0;
            if span.is_multiple_of(blob0) {
                return u64_to_usize_opt(span.div_euclid(blob0));
            }
        }
        if let Some(total_exp_bytes) = experts_bin_bytes
            && row_count > 0
        {
            let per_layer_all = blob0.saturating_mul(row_count as u64);
            if per_layer_all > 0 && total_exp_bytes.is_multiple_of(per_layer_all) {
                return u64_to_usize_opt(total_exp_bytes.div_euclid(per_layer_all));
            }
        }
        None
    });

    NativeExpertsScan {
        latent_dim,
        expert_ff,
        n_experts: inferred_n_experts,
        layers: (row_count > 0).then_some(row_count),
        build: row_build.or(header_build),
    }
}

fn parse_human_param_value(val: &serde_json::Value) -> Option<u64> {
    if let Some(n) = val.as_u64() {
        return (n > 0).then_some(n);
    }
    let compact: String = val
        .as_str()?
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if compact.is_empty() {
        return None;
    }
    let lower = compact.to_ascii_lowercase();
    let (num_str, scale): (&str, u128) = if let Some(s) = lower.strip_suffix('t') {
        (s, 1_000_000_000_000)
    } else if let Some(s) = lower.strip_suffix('b') {
        (s, 1_000_000_000)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, 1_000_000)
    } else if let Some(s) = lower.strip_suffix('k') {
        (s, 1_000)
    } else {
        (lower.as_str(), 1)
    };
    let (whole_s, frac_s) = num_str.split_once('.').unwrap_or((num_str, ""));
    let Ok(whole) = whole_s.parse::<u128>() else {
        return None;
    };
    let mut total = whole.checked_mul(scale)?;
    if !frac_s.is_empty() {
        if !frac_s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut divisor: u128 = 1;
        let mut frac_val: u128 = 0;
        for ch in frac_s.chars().take(9) {
            divisor = divisor.saturating_mul(10);
            frac_val = frac_val
                .saturating_mul(10)
                .saturating_add(u128::from(ch.to_digit(10)?));
        }
        total = total.checked_add(frac_val.saturating_mul(scale).div_euclid(divisor))?;
    }
    match u64::try_from(total) {
        Ok(out) if out > 0 => Some(out),
        _ => None,
    }
}

fn parse_leading_usize_value(val: &serde_json::Value) -> Option<usize> {
    if let Some(n) = val.as_u64() {
        return u64_to_usize_opt(n).filter(|&v| v > 0);
    }
    let digits: String = val
        .as_str()?
        .trim()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    match digits.parse::<usize>() {
        Ok(v) if v > 0 => Some(v),
        _ => None,
    }
}

fn walk_dir_bytes_and_parts(dir: &Path) -> (u64, Vec<String>, bool) {
    let mut total_bytes = 0u64;
    let mut part_files = Vec::new();
    let mut has_mmproj = false;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let entry_path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(entry_path);
                continue;
            }
            if !meta.is_file() {
                continue;
            }
            let rel = match entry_path.strip_prefix(dir) {
                Ok(r) => r.to_string_lossy().replace('\\', "/"),
                Err(_e) => entry.file_name().to_string_lossy().into_owned(),
            };
            if rel.ends_with(PART_SUFFIX) {
                part_files.push(format!("incomplete shard: {rel}"));
                continue;
            }
            let lower_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if cur == dir && lower_name.starts_with(MMPROJ_PREFIX) && lower_name.ends_with(GGUF_EXT)
            {
                has_mmproj = meta.len() > 0;
            }
            total_bytes = total_bytes.saturating_add(meta.len());
        }
    }
    part_files.sort();
    (total_bytes, part_files, has_mmproj)
}

fn dir_has_nonempty_f32_scale(scales_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(scales_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(F32_EXT)
            && nonempty_file_size(&entry.path()).is_some()
    })
}

fn dir_has_nonempty_tokenizer(tok_dir: &Path) -> bool {
    nonempty_file_size(&tok_dir.join(FILE_TOKENIZER_JSON)).is_some()
        || nonempty_file_size(&tok_dir.join(FILE_VOCAB_JSON)).is_some()
}

fn find_ple_gguf_params(dir: &Path) -> u64 {
    let exact = dir.join(STRATA_FILE_PLE_FP8_GGUF);
    if exact.is_file()
        && let Some(hdr) = inspect_gguf_header_summary(&exact)
    {
        return hdr.params_total;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if lower.starts_with(STRATA_PLE_PREFIX)
            && lower.ends_with(GGUF_EXT)
            && let Some(hdr) = inspect_gguf_header_summary(&entry.path())
        {
            return hdr.params_total;
        }
    }
    0
}

/// Inspect a local Strata latent-MoE pack directory (`L189.A`, `L191.A`).
///
/// Verifies required core files, rejects incomplete `.part` shards, sums directory bytes
/// recursively, and extracts structural geometry.
#[must_use]
pub fn inspect_local_strata_pack(dir: &Path) -> Option<StrataPackManifestSummary> {
    if !is_strata_pack_dir(dir) {
        return None;
    }
    let probe = read_strata_model_json_probe(dir);
    let experts_bin_bytes = nonempty_file_size(&dir.join(STRATA_FILE_EXPERTS_BIN));
    let native_scan = match std::fs::read_to_string(dir.join(STRATA_FILE_NATIVE_EXPERTS_TXT)) {
        Ok(text) if text.trim_start().starts_with(NATIVE_EXPERTS_HEADER_PREFIX) => {
            Some(scan_native_experts_txt(&text, experts_bin_bytes))
        }
        _ => None,
    };
    let skeleton_hdr = inspect_gguf_header_summary(&dir.join(STRATA_FILE_SKELETON_GGUF));

    let expert_build = native_scan
        .and_then(|s| s.build)
        .or_else(|| {
            probe
                .as_ref()
                .and_then(|p| p.build.as_deref().or(p.model_name.as_deref()))
                .map(infer_strata_expert_build)
        })
        .unwrap_or_else(|| {
            infer_strata_expert_build(dir.file_name().and_then(|s| s.to_str()).unwrap_or(""))
        });

    let mut missing = Vec::new();
    for required in [
        STRATA_FILE_SKELETON_GGUF,
        STRATA_FILE_EXPERTS_BIN,
        STRATA_FILE_NATIVE_EXPERTS_TXT,
        STRATA_FILE_INDEX_TXT,
        STRATA_FILE_LABELS_BIN,
    ] {
        if nonempty_file_size(&dir.join(required)).is_none() {
            missing.push(required.to_owned());
        }
    }
    let q8_size = nonempty_file_size(&dir.join(STRATA_FILE_LATENT_DENSE_Q8));
    let q4_size = nonempty_file_size(&dir.join(STRATA_FILE_LATENT_DENSE_Q4));
    if q8_size.is_none() && q4_size.is_none() {
        missing.push(STRATA_FILE_LATENT_DENSE_Q4.to_owned());
    }
    if expert_build == StrataPackExpertBuild::Q3K
        && !dir_has_nonempty_f32_scale(&dir.join(DIR_SCALES))
    {
        missing.push("scales/l0.f32".to_owned());
    }
    if !dir_has_nonempty_tokenizer(&dir.join(DIR_TOKENIZER)) {
        missing.push("tokenizer/tokenizer.json".to_owned());
    }
    let (total_bytes, part_errors, has_mmproj) = walk_dir_bytes_and_parts(dir);
    missing.extend(part_errors);

    let latent_dim = probe
        .as_ref()
        .and_then(|p| p.latent_dim)
        .or_else(|| native_scan.and_then(|s| s.latent_dim));
    let layers = skeleton_hdr
        .as_ref()
        .and_then(|h| h.layers)
        .or_else(|| probe.as_ref().and_then(|p| p.layers))
        .or_else(|| native_scan.and_then(|s| s.layers));
    let max_context = skeleton_hdr
        .as_ref()
        .and_then(|h| h.max_context)
        .or_else(|| probe.as_ref().and_then(|p| p.context));
    let n_experts = skeleton_hdr
        .as_ref()
        .and_then(|h| h.n_experts)
        .or_else(|| probe.as_ref().and_then(|p| p.experts))
        .or_else(|| native_scan.and_then(|s| s.n_experts));
    let n_experts_active = skeleton_hdr
        .as_ref()
        .and_then(|h| h.n_experts_active)
        .or_else(|| {
            probe
                .as_ref()
                .and_then(|p| p.experts_per_token.as_ref())
                .and_then(parse_leading_usize_value)
        });
    let expert_ff = skeleton_hdr
        .as_ref()
        .and_then(|h| h.expert_ff)
        .or_else(|| native_scan.and_then(|s| s.expert_ff));

    let skeleton_params = skeleton_hdr.as_ref().map_or(0, |h| h.params_total);
    let ple_params = find_ple_gguf_params(dir);
    let du_params = if let Some(sz) = q4_size {
        sz.div_euclid(Q4_0_BLOCK_BYTES)
            .saturating_mul(Q_BLOCK_ELEMS)
    } else if let Some(sz) = q8_size {
        sz.div_euclid(Q8_0_BLOCK_BYTES)
            .saturating_mul(Q_BLOCK_ELEMS)
    } else {
        0
    };
    let (routed_total, routed_active) = match (layers, latent_dim, expert_ff, n_experts) {
        (Some(l), Some(ell), Some(ff), Some(e)) => {
            let per_exp = 3u64
                .saturating_mul(u64::from(ell))
                .saturating_mul(ff as u64);
            let tot = (l as u64).saturating_mul(e as u64).saturating_mul(per_exp);
            let k = n_experts_active.unwrap_or_else(|| e.clamp(1, 8)).min(e);
            (
                tot,
                (l as u64).saturating_mul(k as u64).saturating_mul(per_exp),
            )
        }
        _ => (0, 0),
    };
    let structural_total = skeleton_params
        .saturating_add(routed_total)
        .saturating_add(du_params)
        .saturating_add(ple_params);
    let structural_active = skeleton_params
        .saturating_add(routed_active)
        .saturating_add(du_params.div_euclid(4));

    let probe_total = probe
        .as_ref()
        .and_then(|p| p.params.as_ref())
        .and_then(parse_human_param_value);
    let probe_active = probe
        .as_ref()
        .and_then(|p| p.active_params.as_ref())
        .and_then(parse_human_param_value);
    let (params_total, params_active) = match (structural_total > 0, probe_total) {
        (true, Some(pt)) if structural_total >= pt.div_euclid(2) => (
            Some(structural_total),
            Some(probe_active.unwrap_or_else(|| structural_active.max(1))),
        ),
        (_, Some(pt)) => (
            Some(pt),
            Some(probe_active.unwrap_or_else(|| structural_active.max(pt.div_euclid(10)))),
        ),
        (true, None) => (Some(structural_total), Some(structural_active.max(1))),
        (false, None) => (None, None),
    };

    let skeleton_architecture = skeleton_hdr.and_then(|h| h.architecture);
    let probe_arch = probe
        .as_ref()
        .and_then(|p| p.architecture.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let architecture = match (probe_arch, skeleton_architecture.as_deref()) {
        (Some(pa), Some(sa)) if !pa.eq_ignore_ascii_case(sa) => Some(format!("{pa} ({sa})")),
        (Some(pa), _) => Some(pa),
        (None, Some(sa)) => Some(sa.to_owned()),
        (None, None) => Some("latent sparse MoE".to_owned()),
    };

    Some(StrataPackManifestSummary {
        model_name: probe.and_then(|p| p.model_name),
        architecture,
        skeleton_architecture,
        expert_build,
        latent_dim,
        layers,
        max_context,
        params_total,
        params_active,
        n_experts,
        n_experts_active,
        has_latent_dense_q8: q8_size.is_some(),
        has_latent_dense_q4: q4_size.is_some(),
        has_dense_bin: nonempty_file_size(&dir.join(STRATA_FILE_DENSE_BIN)).is_some(),
        has_mtp: nonempty_file_size(&dir.join(DIR_MTP).join(STRATA_FILE_DENSE_BIN)).is_some(),
        has_mmproj,
        missing_required: missing,
        total_bytes,
    })
}
