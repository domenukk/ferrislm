//! `SafeTensors` checkpoint discovery, `config.json` + `hf_quant_config.json` validation, and
//! canonical tensor descriptor types for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`,
//! `Track L202`).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use flm_common::{DType, Error, Result};
#[cfg(not(target_arch = "wasm32"))]
use flm_safetensors::open_file_source;
use flm_safetensors::{
    FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX, GgufTensorType, SafeTensors,
};
use serde::Deserialize;

use crate::arch::inkling::{
    ARCH_TAG_INKLING2_LOOP, ARCH_TAG_INKLING2_LOOP_CAUSAL, InklingLoopConfig,
    MODEL_TYPE_INKLING2_LOOP, MODEL_TYPE_INKLING2_LOOP_TEXT,
};

/// Standard Hugging Face model configuration filename.
pub const FILE_CONFIG_JSON: &str = "config.json";
/// Optional `modelopt` per-tensor quantization recipe filename.
pub const FILE_HF_QUANT_CONFIG_JSON: &str = "hf_quant_config.json";
const SAFETENSORS_EXT: &str = "safetensors";
const SAFETENSORS_INDEX_SUFFIX: &str = ".safetensors.index.json";
const MTP_SAFETENSORS_FILENAME: &str = "mtp.safetensors";
const MODEL_SHARD_PREFIX: &str = "model";

const IGNORED_TENSOR_SUBSTRINGS: [&str; 5] = [
    "visual.",
    "vision_tower.",
    "mtp.",
    "markov_head",
    "nextn_predict",
];

#[derive(Debug, Deserialize)]
struct InklingTextProbe {
    #[serde(default)]
    model_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InklingConfigProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    text_config: Option<InklingTextProbe>,
}

#[derive(Debug, Deserialize)]
struct HfQuantConfig {
    #[serde(default)]
    model: Option<HfQuantModelSection>,
}

#[derive(Debug, Deserialize)]
struct HfQuantModelSection {
    #[serde(default)]
    parameter_groups: Vec<HfQuantParamGroup>,
}

#[derive(Debug, Deserialize)]
struct HfQuantParamGroup {
    #[serde(default)]
    weight_transform: Option<String>,
    #[serde(default)]
    tensors: Vec<String>,
}

/// Transform applied when materializing a spine `F32` tensor from `SafeTensors`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F32TransformKind {
    /// Transpose `[rows, cols]` -> `[cols, rows]` (`rel_logits_proj.proj`).
    Transpose2d {
        /// HF row dimension.
        rows: usize,
        /// HF column dimension.
        cols: usize,
    },
    /// Reverse axis `0` and transpose `[rows, cols]` -> `[cols, rows]` (`static_w`).
    FlipAxis0Transpose2d {
        /// HF row dimension (`sconv_kernel_size`).
        rows: usize,
        /// HF column dimension (`kv_dim`).
        cols: usize,
    },
}

/// Storage and quantization scheme of one 3D stacked HF expert tensor (`w13_weight` or `w2_weight`).
#[derive(Debug, Clone)]
pub enum ExpertQuantScheme {
    /// Unquantized floating-point (`BF16`, `F16`, or `F32`).
    Unquantized {
        /// `SafeTensors` storage dtype.
        dtype: DType,
    },
    /// `modelopt` `NVFP4` (`U8` packed nibbles + `F8_E4M3` per-16 scales + per-expert `outer_scales`).
    ModeloptNvfp4 {
        /// Companion `*_weight_scale` tensor name in `SafeTensors`.
        scale_name: String,
        /// Per-expert outer scale (`amax[e] / denom[0]`, or `1.0` when `amax`/`denom` are absent).
        outer_scales: Vec<f32>,
        /// `true` when `cols % 64 == 0` and repacked losslessly to native `GGML_TYPE_NVFP4`.
        native_ggml_nvfp4: bool,
    },
    /// `modelopt` `MXFP8` (`F8_E4M3` weights + `U8` `UE8M0` per-32 scales).
    ModeloptMxfp8 {
        /// Companion `*_weight_scale` tensor name in `SafeTensors`.
        scale_name: String,
    },
}

/// Resolved source mapping for one canonical `Inkling` GGUF tensor name inside a `SafeTensors` archive.
#[derive(Debug, Clone)]
pub enum CanonicalTensorSource {
    /// Direct row-major floating-point tensor (`F32`, `BF16`, or `F16`).
    Direct {
        /// Exact tensor name in the `SafeTensors` archive.
        hf_name: String,
        /// `SafeTensors` storage dtype.
        st_dtype: DType,
    },
    /// Small spine tensor decoded to `F32` with an axis transpose or flip+transpose.
    TransformedF32 {
        /// Exact tensor name in the `SafeTensors` archive.
        hf_name: String,
        /// `SafeTensors` storage dtype.
        st_dtype: DType,
        /// Layout transformation into runner canonical order.
        transform: F32TransformKind,
    },
    /// Cross-pass `loop_msg_query.weight` stacked from global `queries` + `kv_queries`.
    CrossPassMsgQuery {
        /// Name of `middle_cycle_cross_pass_queries`.
        q_name: String,
        /// Storage dtype of `q_name`.
        q_dtype: DType,
        /// Name of `middle_cycle_cross_pass_kv_queries`.
        kv_name: String,
        /// Storage dtype of `kv_name`.
        kv_dtype: DType,
        /// Zero-based core layer offset (`layer - core_start`).
        core_offset: usize,
        /// Model `hidden_size`.
        hidden: usize,
    },
    /// 3D stacked routed MoE expert tensor (`w13_weight` or `w2_weight`).
    Experts {
        /// Exact weight tensor name in `SafeTensors`.
        hf_name: String,
        /// `true` for `w13_weight` (interleaved gate/up rows `[0::2]` / `[1::2]`).
        is_w13: bool,
        /// Number of experts (`n_routed_experts`).
        num_experts: usize,
        /// Output rows per expert (`2 * inter` for `w13`, `hidden` for `w2`).
        rows: usize,
        /// Input columns per expert (`hidden` for `w13`, `inter` for `w2`).
        cols: usize,
        /// Quantization scheme & companion tensors.
        scheme: ExpertQuantScheme,
    },
}

/// Validated metadata entry for one canonical tensor in [`super::InklingSafetensorsReader`].
#[derive(Debug, Clone)]
pub struct CanonicalTensorEntry {
    /// Exposed `GGUF` dtype consumed by `InklingGgufRunner` and `InklingGpuRunner`.
    pub exposed_dtype: GgufTensorType,
    /// Exposed `GGUF`-ordered dimensions (`[ne0, ne1, ...]`).
    pub dims: Vec<u64>,
    /// Exposed byte length for the full tensor in `exposed_dtype`.
    pub byte_len: usize,
    /// Backing `SafeTensors` source descriptor.
    pub source: CanonicalTensorSource,
}

/// Returns `true` when `name` belongs to vision or MTP auxiliary weights that are intentionally
/// ignored by the text backbone loader.
#[must_use]
pub fn is_ignored_auxiliary_tensor(name: &str) -> bool {
    IGNORED_TENSOR_SUBSTRINGS
        .iter()
        .any(|sub| name.contains(sub))
}

fn is_safetensors_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(SAFETENSORS_EXT))
}

fn is_safetensors_index_file(path: &Path) -> bool {
    path.is_file()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(SAFETENSORS_INDEX_SUFFIX))
}

fn collect_text_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(dir)?;
    let mut shards = Vec::new();
    for entry_res in entries {
        let entry = entry_res?;
        let p = entry.path();
        if !is_safetensors_file(&p) {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.eq_ignore_ascii_case(MTP_SAFETENSORS_FILENAME) {
            continue;
        }
        if fname.starts_with(MODEL_SHARD_PREFIX) {
            shards.push(p);
        }
    }
    shards.sort();
    Ok(shards)
}

/// Resolves the checkpoint directory for a `SafeTensors` file, index file, or model directory.
#[must_use]
pub fn resolve_safetensors_model_dir(path: &Path) -> Option<PathBuf> {
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    if is_safetensors_file(path) || is_safetensors_index_file(path) {
        return path.parent().map(Path::to_path_buf);
    }
    None
}

/// Returns `true` when `path` is or contains an `inkling2_loop` `SafeTensors` checkpoint
/// (`config.json` declares `inkling2_loop` + loadable `.safetensors` weights).
#[must_use]
pub fn is_inkling_safetensors_checkpoint(path: &Path) -> bool {
    let Some(dir) = resolve_safetensors_model_dir(path) else {
        return false;
    };
    let cfg_path = dir.join(FILE_CONFIG_JSON);
    if !cfg_path.is_file() {
        return false;
    }
    let raw = match std::fs::read_to_string(&cfg_path) {
        Ok(text) => text,
        Err(err) => {
            tracing::trace!(path = %cfg_path.display(), error = %err, "Failed reading config.json during Inkling SafeTensors probe");
            return false;
        }
    };
    let probe: InklingConfigProbe = match serde_json::from_str(&raw) {
        Ok(p) => p,
        Err(err) => {
            tracing::trace!(path = %cfg_path.display(), error = %err, "Failed parsing config.json during Inkling SafeTensors probe");
            return false;
        }
    };
    let is_inkling_arch = probe.model_type.as_deref().is_some_and(|mt| {
        mt.eq_ignore_ascii_case(MODEL_TYPE_INKLING2_LOOP)
            || mt.eq_ignore_ascii_case(MODEL_TYPE_INKLING2_LOOP_TEXT)
    }) || probe
        .text_config
        .as_ref()
        .and_then(|tc| tc.model_type.as_deref())
        .is_some_and(|mt| mt.eq_ignore_ascii_case(MODEL_TYPE_INKLING2_LOOP_TEXT))
        || probe.architectures.iter().any(|a| {
            a.eq_ignore_ascii_case(ARCH_TAG_INKLING2_LOOP)
                || a.eq_ignore_ascii_case(ARCH_TAG_INKLING2_LOOP_CAUSAL)
        });
    if !is_inkling_arch {
        return false;
    }
    if is_safetensors_file(path) || is_safetensors_index_file(path) {
        return true;
    }
    if dir.join(FILE_SAFETENSORS_INDEX).is_file() || dir.join(FILE_MODEL_SAFETENSORS).is_file() {
        return true;
    }
    match collect_text_safetensors_shards(&dir) {
        Ok(shards) => !shards.is_empty(),
        Err(err) => {
            tracing::trace!(path = %dir.display(), error = %err, "Failed listing SafeTensors shards");
            false
        }
    }
}

/// Opens the `SafeTensors` archive (single file, `model.safetensors.index.json`, or
/// `model-*.safetensors` shards) and parses `config.json` + optional `hf_quant_config.json`.
///
/// # Errors
/// Returns [`Error`] if `config.json` is missing/invalid or no `SafeTensors` weights exist.
pub fn open_inkling_safetensors_archive(
    path: &Path,
) -> Result<(
    PathBuf,
    InklingLoopConfig,
    SafeTensors,
    BTreeMap<String, String>,
)> {
    let model_dir = resolve_safetensors_model_dir(path).ok_or_else(|| {
        Error::Config(format!(
            "Path {} is not a valid Inkling SafeTensors directory or weight file",
            path.display()
        ))
    })?;
    let cfg_path = model_dir.join(FILE_CONFIG_JSON);
    let raw_cfg = std::fs::read_to_string(&cfg_path).map_err(|err| {
        Error::Config(format!(
            "Failed reading Inkling config {}: {err}",
            cfg_path.display()
        ))
    })?;
    let cfg_val: serde_json::Value = serde_json::from_str(&raw_cfg).map_err(|err| {
        Error::Config(format!(
            "Failed parsing Inkling config {}: {err}",
            cfg_path.display()
        ))
    })?;
    let config = InklingLoopConfig::from_config_json(&cfg_val)
        .map_err(|err| Error::Config(err.to_string()))?;

    let archive = if is_safetensors_file(path) || is_safetensors_index_file(path) {
        SafeTensors::open(path)?
    } else if model_dir.join(FILE_SAFETENSORS_INDEX).is_file() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            SafeTensors::open_sharded(model_dir.join(FILE_SAFETENSORS_INDEX))?
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(Error::Config(
                "Sharded SafeTensors index file opening from filesystem paths is unsupported on wasm32"
                    .to_owned(),
            ));
        }
    } else if model_dir.join(FILE_MODEL_SAFETENSORS).is_file() {
        SafeTensors::open(model_dir.join(FILE_MODEL_SAFETENSORS))?
    } else {
        let shards = collect_text_safetensors_shards(&model_dir)?;
        match shards.as_slice() {
            [] => {
                return Err(Error::Config(format!(
                    "No SafeTensors weight shards found in {}",
                    model_dir.display()
                )));
            }
            [single] => SafeTensors::open(single)?,
            #[cfg(not(target_arch = "wasm32"))]
            many => {
                let mut sources = Vec::with_capacity(many.len());
                for shard in many {
                    sources.push(open_file_source(shard)?);
                }
                SafeTensors::from_sharded_sources(sources, BTreeMap::new())?
            }
            #[cfg(target_arch = "wasm32")]
            _many => {
                return Err(Error::Config(
                    "Unindexed multi-shard SafeTensors file opening from filesystem paths is unsupported on wasm32"
                        .to_owned(),
                ));
            }
        }
    };

    let quant_schemes = load_optional_hf_quant_schemes(&model_dir)?;
    Ok((model_dir, config, archive, quant_schemes))
}

fn load_optional_hf_quant_schemes(model_dir: &Path) -> Result<BTreeMap<String, String>> {
    let qpath = model_dir.join(FILE_HF_QUANT_CONFIG_JSON);
    if !qpath.is_file() {
        return Ok(BTreeMap::new());
    }
    let raw = std::fs::read_to_string(&qpath)
        .map_err(|err| Error::Config(format!("Failed reading {}: {err}", qpath.display())))?;
    let parsed: HfQuantConfig = serde_json::from_str(&raw)
        .map_err(|err| Error::Config(format!("Failed parsing {}: {err}", qpath.display())))?;
    let mut map = BTreeMap::new();
    if let Some(model) = parsed.model {
        for group in model.parameter_groups {
            let Some(transform) = group.weight_transform else {
                continue;
            };
            for tensor_name in group.tensors {
                if let Some(prev) = map.insert(tensor_name.clone(), transform.clone()) {
                    return Err(Error::Config(format!(
                        "Duplicate hf_quant_config.json entry for '{tensor_name}' ({prev} vs {transform})"
                    )));
                }
            }
        }
    }
    Ok(map)
}
