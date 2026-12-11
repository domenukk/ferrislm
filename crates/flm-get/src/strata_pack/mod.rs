//! Structural multi-format checkpoint classification (`SafeTensors`, `Gguf`, `StrataPack`).
//!
//! Recognizes Strata latent-MoE packs, selects download profiles from host RAM budgets,
//! and inspects local pack completeness (`L189.A`, `L191.A`).
#![forbid(unsafe_code)]

mod gguf_header;
mod local_inspect;

use std::path::Path;

pub use gguf_header::{
    GGML_MXFP4_BLOCK_BYTES, GGML_MXFP4_BLOCK_ELEMS, GGML_TYPE_MXFP4, GgufHeaderSummary,
    ggml_mxfp4_byte_len, ggml_quant_code_label, inspect_gguf_header_summary,
};
pub use local_inspect::{StrataPackManifestSummary, inspect_local_strata_pack, is_strata_pack_dir};
use serde::{Deserialize, Serialize};

use crate::{
    constants::STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES,
    hub::{is_auxiliary_gguf_sidecar, is_gguf_file, is_mmproj_file},
    types::RepoTreeEntry,
};

/// Canonical Strata pack model metadata filename (`model.json`).
pub const STRATA_FILE_MODEL_JSON: &str = "model.json";
/// Canonical Strata trunk skeleton GGUF filename (`model-skeleton.gguf`).
pub const STRATA_FILE_SKELETON_GGUF: &str = "model-skeleton.gguf";
/// Canonical Strata pack dense index filename (`index.txt`).
pub const STRATA_FILE_INDEX_TXT: &str = "index.txt";
/// Canonical Strata pack dense pool filename (`dense.bin`).
pub const STRATA_FILE_DENSE_BIN: &str = "dense.bin";
/// Canonical Strata native latent expert manifest filename (`native_experts.txt`).
pub const STRATA_FILE_NATIVE_EXPERTS_TXT: &str = "native_experts.txt";
/// Canonical Strata latent expert weight archive filename (`experts.bin`).
pub const STRATA_FILE_EXPERTS_BIN: &str = "experts.bin";
/// Canonical Strata per-(layer, expert) routing group table filename (`labels.bin`).
pub const STRATA_FILE_LABELS_BIN: &str = "labels.bin";
/// Canonical Strata `Q8_0` latent `D`/`U` projection archive (`latent_dense_q8.bin`).
pub const STRATA_FILE_LATENT_DENSE_Q8: &str = "latent_dense_q8.bin";
/// Canonical Strata `Q4_0` latent `D`/`U` projection archive (`latent_dense_q4.bin`).
pub const STRATA_FILE_LATENT_DENSE_Q4: &str = "latent_dense_q4.bin";
/// Canonical Strata FP8 per-layer n-gram embedding table (`ple-fp8.gguf`).
pub const STRATA_FILE_PLE_FP8_GGUF: &str = "ple-fp8.gguf";
/// Canonical Strata expert activation profile filename (`profile.bin`).
pub const STRATA_FILE_PROFILE_BIN: &str = "profile.bin";
/// Subdirectory prefix containing per-layer `Q3_K` shared column scales (`scales/l*.f32`).
pub const STRATA_DIR_SCALES_PREFIX: &str = "scales/";
/// Subdirectory prefix containing tokenizer vocabulary, merges, and chat template (`tokenizer/`).
pub const STRATA_DIR_TOKENIZER_PREFIX: &str = "tokenizer/";
/// Subdirectory prefix containing optional Multi-Token Prediction draft weights (`mtp/`).
pub const STRATA_DIR_MTP_PREFIX: &str = "mtp/";

pub(super) const STRATA_PLE_PREFIX: &str = "ple-";
pub(super) const GGUF_EXT: &str = ".gguf";
pub(super) const F32_EXT: &str = ".f32";
pub(super) const MMPROJ_PREFIX: &str = "mmproj";
const SAFETENSORS_EXT: &str = ".safetensors";
const FILE_CONFIG_JSON: &str = "config.json";
const FILE_MODEL_SPEC_JSON: &str = "model_spec.json";
const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const FILE_SAFETENSORS_INDEX_JSON: &str = "model.safetensors.index.json";
const NVFP4_TAG: &str = "nvfp4";
const FP4_SUFFIX: &str = "-fp4";

/// Structural checkpoint format classification for Hugging Face repositories and local directories (`L191.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointPackKind {
    /// Hugging Face `config.json` (or `model_spec.json`) + `.safetensors` checkpoint.
    SafeTensors,
    /// Standalone or sharded `.gguf` checkpoint (at least one primary non-`mmproj` `.gguf`).
    Gguf,
    /// Multi-file Strata latent-MoE pack (`index.txt` + `native_experts.txt` + `model-skeleton.gguf` + `experts.bin`).
    StrataPack,
}

impl CheckpointPackKind {
    /// Classify a remote repository file tree purely from its structural file layout (`L191.A`).
    #[must_use]
    pub fn from_repo_tree(entries: &[RepoTreeEntry]) -> Option<Self> {
        if is_strata_repo_tree(entries) {
            return Some(Self::StrataPack);
        }
        let mut has_config = false;
        let mut has_safetensors = false;
        let mut has_primary_gguf = false;
        for entry in entries {
            let trimmed = entry.path.trim().trim_start_matches("./");
            let lower = trimmed.to_ascii_lowercase();
            if lower == FILE_CONFIG_JSON || lower == FILE_MODEL_SPEC_JSON {
                has_config = true;
            }
            if lower.ends_with(SAFETENSORS_EXT) || lower == FILE_SAFETENSORS_INDEX_JSON {
                has_safetensors = true;
            }
            if is_gguf_file(trimmed)
                && !is_mmproj_file(trimmed)
                && !is_auxiliary_gguf_sidecar(trimmed)
                && !is_strata_gguf_name(&lower)
            {
                has_primary_gguf = true;
            }
        }
        if has_config && has_safetensors {
            Some(Self::SafeTensors)
        } else if has_primary_gguf {
            Some(Self::Gguf)
        } else {
            None
        }
    }

    /// Classify a local filesystem path (directory or single `.gguf` file) purely from its structural layout (`L191.A`).
    #[must_use]
    pub fn from_local_path(path: &Path) -> Option<Self> {
        if path.is_file() {
            let name = path.file_name().and_then(|s| s.to_str())?;
            let lower = name.to_ascii_lowercase();
            return (is_gguf_file(name)
                && !is_mmproj_file(name)
                && !is_auxiliary_gguf_sidecar(name)
                && !is_strata_gguf_name(&lower))
            .then_some(Self::Gguf);
        }
        if !path.is_dir() {
            return None;
        }
        if has_strata_core_four_files(path) && !local_inspect::has_ferrislm_native_model_json(path)
        {
            return Some(Self::StrataPack);
        }
        if is_strata_pack_dir(path) {
            return None;
        }
        let has_config =
            path.join(FILE_CONFIG_JSON).is_file() || path.join(FILE_MODEL_SPEC_JSON).is_file();
        if has_config && dir_has_matching_file(path, is_safetensors_dir_entry) {
            Some(Self::SafeTensors)
        } else if dir_has_matching_file(path, is_primary_gguf_dir_entry) {
            Some(Self::Gguf)
        } else {
            None
        }
    }
}

/// Classify a remote repository file tree into a [`CheckpointPackKind`] (`L191.A`).
#[must_use]
pub fn classify_repo_checkpoint_kind(entries: &[RepoTreeEntry]) -> Option<CheckpointPackKind> {
    CheckpointPackKind::from_repo_tree(entries)
}

/// Classify a local directory or `.gguf` file into a [`CheckpointPackKind`] (`L191.A`).
#[must_use]
pub fn classify_local_checkpoint_kind(path: &Path) -> Option<CheckpointPackKind> {
    CheckpointPackKind::from_local_path(path)
}

fn is_strata_gguf_name(lower_rel_path: &str) -> bool {
    let base = lower_rel_path.rsplit('/').next().unwrap_or(lower_rel_path);
    base == STRATA_FILE_SKELETON_GGUF
        || (base.starts_with(STRATA_PLE_PREFIX) && base.ends_with(GGUF_EXT))
}

fn has_strata_core_four_files(dir: &Path) -> bool {
    dir.join(STRATA_FILE_INDEX_TXT).is_file()
        && dir.join(STRATA_FILE_NATIVE_EXPERTS_TXT).is_file()
        && dir.join(STRATA_FILE_SKELETON_GGUF).is_file()
        && dir.join(STRATA_FILE_EXPERTS_BIN).is_file()
}

fn is_safetensors_dir_entry(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == FILE_MODEL_SAFETENSORS
        || lower == FILE_SAFETENSORS_INDEX_JSON
        || lower.ends_with(SAFETENSORS_EXT)
}

fn is_primary_gguf_dir_entry(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    is_gguf_file(name)
        && !is_mmproj_file(name)
        && !is_auxiliary_gguf_sidecar(name)
        && !is_strata_gguf_name(&lower)
}

fn dir_has_matching_file(dir: &Path, pred: fn(&str) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if let Some(name) = entry.file_name().to_str()
            && pred(name)
            && entry.path().is_file()
        {
            return true;
        }
    }
    false
}

/// Download subset selector for Strata latent-MoE packs (`L189.A`, `L191.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrataDownloadProfile {
    /// Automatically choose [`Self::MobileLowRam`] when total host RAM is `<= 24 GiB` (or on `wasm32`),
    /// and [`Self::Full`] on higher-memory workstations (`L191.A`).
    #[default]
    Auto,
    /// Download all repository files including both `Q8_0`/`Q4_0` D/U, `mtp/`, `mmproj`, and `dense.bin`.
    Full,
    /// Desktop text core: retains `latent_dense_q8.bin` + `latent_dense_q4.bin` + `dense.bin` + core pack, skipping `mtp/` and `mmproj`.
    CoreText,
    /// Mobile low-RAM streaming (`--mobile`): keeps `model-skeleton.gguf`, `latent_dense_q4.bin`, `experts.bin`, `ple-*.gguf`, `labels.bin`, `index.txt`, `native_experts.txt`, `scales/`, `tokenizer/`, and `model.json`, omitting `latent_dense_q8.bin`, `dense.bin`, `mtp/`, `mmproj`, and `profile.bin`.
    MobileLowRam,
}

impl StrataDownloadProfile {
    /// Resolve [`Self::Auto`] into a concrete profile given `total_ram_bytes` (`L191.A`).
    #[must_use]
    pub const fn resolve_for_total_ram_bytes(self, total_ram_bytes: Option<u64>) -> Self {
        match self {
            Self::Full | Self::CoreText | Self::MobileLowRam => self,
            Self::Auto => match total_ram_bytes {
                Some(ram) if ram <= STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES => Self::MobileLowRam,
                None if cfg!(target_arch = "wasm32") => Self::MobileLowRam,
                Some(_) | None => Self::Full,
            },
        }
    }

    /// Resolve [`Self::Auto`] against the current host's probed physical RAM (`L191.A`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn resolve_for_host(self) -> Self {
        if !matches!(self, Self::Auto) {
            return self;
        }
        let host_ram = flm_common::sys_mem::probe_host_memory().map(|m| m.total_bytes);
        self.resolve_for_total_ram_bytes(host_ram)
    }

    /// Resolve [`Self::Auto`] on `wasm32` where host physical RAM probing is unavailable (`L191.A`).
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn resolve_for_host(self) -> Self {
        if !matches!(self, Self::Auto) {
            return self;
        }
        self.resolve_for_total_ram_bytes(None)
    }
}

/// Expert weight quantization variant of a Strata latent-MoE pack (`L189.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrataPackExpertBuild {
    /// `Q3_K` gate/up + `IQ4_NL` down + per-layer `scales/l*.f32` shared column scales.
    Q3K,
    /// `NVFP4` gate/up/down + per-expert 16-byte `[s_gate, s_up, s_down, 0]` scale tail (no `scales/`).
    Nvfp4,
}

impl StrataPackExpertBuild {
    /// Canonical quantization label (`"Q3_K"` or `"NVFP4"`).
    #[must_use]
    pub const fn as_quant_label(self) -> &'static str {
        match self {
            Self::Q3K => "Q3_K",
            Self::Nvfp4 => "NVFP4",
        }
    }
}

/// Semantic role of an individual file inside a Strata latent-MoE pack (`L189.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrataPackFileRole {
    /// Pack descriptor (`model.json`).
    ModelManifest,
    /// Trunk non-expert skeleton GGUF (`model-skeleton.gguf`).
    CoreSkeleton,
    /// Latent routed expert blob archive (`experts.bin`).
    CoreExperts,
    /// Native latent expert per-layer table (`native_experts.txt`).
    CoreNativeExperts,
    /// Expert-to-group routing labels (`labels.bin`).
    CoreLabels,
    /// Dense pack index (`index.txt`).
    CoreIndex,
    /// Auxiliary dense tensor pool (`dense.bin`).
    AuxiliaryDensePool,
    /// Per-layer `Q3_K` column scale file (`scales/l*.f32`).
    CoreColumnScale,
    /// `Q8_0` latent `D`/`U` dense projections (`latent_dense_q8.bin`).
    LatentDenseQ8,
    /// `Q4_0` latent `D`/`U` dense projections (`latent_dense_q4.bin`).
    LatentDenseQ4,
    /// Per-layer n-gram embedding GGUF table (`ple-fp8.gguf` or `ple-*.gguf`).
    CorePleTable,
    /// Tokenizer asset (`tokenizer/*`).
    CoreTokenizer,
    /// Optional Multi-Token Prediction speculative draft asset (`mtp/*`).
    OptionalMtp,
    /// Optional multimodal vision projector (`mmproj*.gguf`).
    OptionalMmproj,
    /// Optional GPU cache activation frequency profile (`profile.bin`).
    OptionalProfile,
    /// Non-weight repository metadata, license, or README file.
    Metadata,
}

/// Classify a repository-relative path within a Strata latent-MoE pack (`L189.A`).
#[must_use]
pub fn classify_strata_pack_file(rel_path: &str) -> StrataPackFileRole {
    let trimmed = rel_path.trim().trim_start_matches("./");
    let lower = trimmed.to_ascii_lowercase();
    if lower == STRATA_FILE_MODEL_JSON {
        StrataPackFileRole::ModelManifest
    } else if lower == STRATA_FILE_SKELETON_GGUF {
        StrataPackFileRole::CoreSkeleton
    } else if lower == STRATA_FILE_EXPERTS_BIN {
        StrataPackFileRole::CoreExperts
    } else if lower == STRATA_FILE_NATIVE_EXPERTS_TXT {
        StrataPackFileRole::CoreNativeExperts
    } else if lower == STRATA_FILE_LABELS_BIN {
        StrataPackFileRole::CoreLabels
    } else if lower == STRATA_FILE_INDEX_TXT {
        StrataPackFileRole::CoreIndex
    } else if lower == STRATA_FILE_DENSE_BIN {
        StrataPackFileRole::AuxiliaryDensePool
    } else if lower == STRATA_FILE_LATENT_DENSE_Q8 {
        StrataPackFileRole::LatentDenseQ8
    } else if lower == STRATA_FILE_LATENT_DENSE_Q4 {
        StrataPackFileRole::LatentDenseQ4
    } else if lower == STRATA_FILE_PLE_FP8_GGUF
        || (lower.starts_with(STRATA_PLE_PREFIX) && lower.ends_with(GGUF_EXT))
    {
        StrataPackFileRole::CorePleTable
    } else if lower.starts_with(STRATA_DIR_SCALES_PREFIX) && lower.ends_with(F32_EXT) {
        StrataPackFileRole::CoreColumnScale
    } else if lower.starts_with(STRATA_DIR_TOKENIZER_PREFIX) {
        StrataPackFileRole::CoreTokenizer
    } else if lower.starts_with(STRATA_DIR_MTP_PREFIX) {
        StrataPackFileRole::OptionalMtp
    } else if lower.starts_with(MMPROJ_PREFIX) && lower.ends_with(GGUF_EXT) {
        StrataPackFileRole::OptionalMmproj
    } else if lower == STRATA_FILE_PROFILE_BIN {
        StrataPackFileRole::OptionalProfile
    } else {
        StrataPackFileRole::Metadata
    }
}

/// Returns `true` when a repository file list structurally represents a Strata pack
/// (`index.txt` + `native_experts.txt` + `model-skeleton.gguf` + `experts.bin`, `L191.A`).
#[must_use]
pub fn is_strata_repo_tree(entries: &[RepoTreeEntry]) -> bool {
    let mut has_index = false;
    let mut has_skeleton = false;
    let mut has_native_experts = false;
    let mut has_experts_bin = false;
    for entry in entries {
        match classify_strata_pack_file(&entry.path) {
            StrataPackFileRole::CoreIndex => has_index = true,
            StrataPackFileRole::CoreSkeleton => has_skeleton = true,
            StrataPackFileRole::CoreNativeExperts => has_native_experts = true,
            StrataPackFileRole::CoreExperts => has_experts_bin = true,
            _ => {}
        }
    }
    has_index && has_skeleton && has_native_experts && has_experts_bin
}

/// Filter a Strata repository's file list according to `profile` resolved for `total_ram_bytes` (`L191.A`).
#[must_use]
pub fn filter_strata_repo_files_for_ram(
    entries: Vec<RepoTreeEntry>,
    profile: StrataDownloadProfile,
    total_ram_bytes: Option<u64>,
) -> Vec<RepoTreeEntry> {
    if CheckpointPackKind::from_repo_tree(&entries) != Some(CheckpointPackKind::StrataPack) {
        return entries;
    }
    let effective = profile.resolve_for_total_ram_bytes(total_ram_bytes);
    if effective == StrataDownloadProfile::Full {
        return entries;
    }
    let has_q4 = entries
        .iter()
        .any(|e| classify_strata_pack_file(&e.path) == StrataPackFileRole::LatentDenseQ4);
    entries
        .into_iter()
        .filter(|entry| {
            let role = classify_strata_pack_file(&entry.path);
            match effective {
                StrataDownloadProfile::Auto | StrataDownloadProfile::Full => true,
                StrataDownloadProfile::CoreText => !matches!(
                    role,
                    StrataPackFileRole::OptionalMtp | StrataPackFileRole::OptionalMmproj
                ),
                StrataDownloadProfile::MobileLowRam => match role {
                    StrataPackFileRole::ModelManifest
                    | StrataPackFileRole::CoreSkeleton
                    | StrataPackFileRole::CoreExperts
                    | StrataPackFileRole::CoreNativeExperts
                    | StrataPackFileRole::CoreLabels
                    | StrataPackFileRole::CoreIndex
                    | StrataPackFileRole::CoreColumnScale
                    | StrataPackFileRole::LatentDenseQ4
                    | StrataPackFileRole::CorePleTable
                    | StrataPackFileRole::CoreTokenizer
                    | StrataPackFileRole::Metadata => true,
                    StrataPackFileRole::LatentDenseQ8 => !has_q4,
                    StrataPackFileRole::AuxiliaryDensePool
                    | StrataPackFileRole::OptionalMtp
                    | StrataPackFileRole::OptionalMmproj
                    | StrataPackFileRole::OptionalProfile => false,
                },
            }
        })
        .collect()
}

/// Filter a Strata repository's file list according to [`StrataDownloadProfile`], resolving
/// [`StrataDownloadProfile::Auto`] from the current host's physical RAM (`L189.A`, `L191.A`).
#[must_use]
pub fn filter_strata_repo_files(
    entries: Vec<RepoTreeEntry>,
    profile: StrataDownloadProfile,
) -> Vec<RepoTreeEntry> {
    let resolved = profile.resolve_for_host();
    filter_strata_repo_files_for_ram(entries, resolved, None)
}

/// Infer [`StrataPackExpertBuild`] from a build label, `native_experts.txt` header, or directory hint.
#[must_use]
pub fn infer_strata_expert_build(hint: &str) -> StrataPackExpertBuild {
    let lower = hint.trim().to_ascii_lowercase();
    if lower.contains(NVFP4_TAG) || lower.ends_with(FP4_SUFFIX) {
        StrataPackExpertBuild::Nvfp4
    } else {
        StrataPackExpertBuild::Q3K
    }
}
