//! Checkpoint discovery, tokenizer loading, EOS collection, and descriptor synthesis for
//! `Inkling-2-Mini` (`inkling2_loop`) `GGUF` and `SafeTensors` checkpoints (`Track L202`).

#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{Error, Result};
use flm_model::{
    arch::inkling::GGUF_ARCH_INKLING2_LOOP,
    modules::looped_core::{
        InklingWeightReader, is_inkling_safetensors_checkpoint,
        safetensors_loader::resolve_safetensors_model_dir,
    },
};
use flm_safetensors::{FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX, GgufMappedStore};
use flm_tokenizer::{
    Tokenizer, chat_template::dialects::inkling2::INKLING2_MODEL_END_SAMPLING,
    load_tokenizer_from_dir, load_tokenizer_from_gguf_file,
};
use serde::Deserialize;

use crate::{
    backend::ModelDescriptor,
    inference::descriptor::{ManifestEntry, ModelDigest, ModelFormat},
};

const DEFAULT_MODEL_NAME: &str = "inkling2-loop";
const GGUF_EXTENSION: &str = "gguf";
const MMPROJ_PREFIX: &str = "mmproj";
const FILE_CONFIG_JSON: &str = "config.json";
const FILE_GENERATION_CONFIG_JSON: &str = "generation_config.json";
const FILE_TOKENIZER_JSON: &str = "tokenizer.json";
const QUANT_LABEL_GGUF_NVFP4: &str = "gguf-nvfp4-q4_k_m";
const QUANT_LABEL_GGUF_LOOPED: &str = "gguf-looped";
const QUANT_LABEL_ST_NVFP4_MXFP8: &str = "safetensors-nvfp4-mxfp8";
const QUANT_LABEL_ST_NVFP4: &str = "safetensors-nvfp4";
const QUANT_LABEL_ST_MXFP8: &str = "safetensors-mxfp8";
const QUANT_LABEL_ST_FLOAT: &str = "safetensors-bf16";
const LICENSE_CANDIDATES: &[&str] = &["LICENSE", "LICENSE.txt", "LICENSE.md"];

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenField {
    Single(u32),
    Multiple(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct OptionalEosConfig {
    #[serde(default)]
    eos_token_id: Option<EosTokenField>,
}

/// Resolved on-disk format and primary weight path for an `inkling2_loop` checkpoint.
#[derive(Debug, Clone)]
pub enum InklingCheckpointSource {
    /// `GGUF` checkpoint (`*.gguf`).
    Gguf {
        /// Primary `.gguf` file path.
        gguf_path: PathBuf,
        /// Parent model directory containing optional `tokenizer.json` / `config.json`.
        model_dir: PathBuf,
    },
    /// Hugging Face `SafeTensors` checkpoint (`config.json` + `.safetensors` / `.index.json`).
    Safetensors {
        /// Original checkpoint directory or weight/index file path.
        weight_path: PathBuf,
        /// Model directory containing `config.json` and `tokenizer.json`.
        model_dir: PathBuf,
    },
}

impl InklingCheckpointSource {
    /// Model directory containing tokenizer and configuration files.
    #[must_use]
    pub fn model_dir(&self) -> &Path {
        match self {
            Self::Gguf { model_dir, .. } | Self::Safetensors { model_dir, .. } => model_dir,
        }
    }

    /// Primary file or directory path passed to `InklingGgufRunner` / `InklingGpuRunner`.
    #[must_use]
    pub fn runner_path(&self) -> &Path {
        match self {
            Self::Gguf { gguf_path, .. } => gguf_path,
            Self::Safetensors { weight_path, .. } => weight_path,
        }
    }

    /// Descriptor storage format (`Some(ModelFormat::Safetensors)` for `SafeTensors`, `None` for GGUF).
    #[must_use]
    pub const fn descriptor_format(&self) -> Option<ModelFormat> {
        match self {
            Self::Gguf { .. } => None,
            Self::Safetensors { .. } => Some(ModelFormat::Safetensors),
        }
    }
}

/// Resolves the primary `.gguf` path for a file or model directory, returning `None` when none exists.
#[must_use]
pub fn resolve_primary_gguf_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case(GGUF_EXTENSION));
        return is_gguf.then(|| path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let entries = match std::fs::read_dir(path) {
        Ok(iter) => iter,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "Failed scanning dir for GGUF");
            return None;
        }
    };
    let mut candidates = Vec::new();
    for entry_res in entries {
        let entry = match entry_res {
            Ok(item) => item,
            Err(err) => {
                tracing::trace!(error = %err, "Skipping unreadable directory entry");
                continue;
            }
        };
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_gguf = p
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case(GGUF_EXTENSION));
        if !is_gguf {
            continue;
        }
        let is_mmproj = p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().starts_with(MMPROJ_PREFIX));
        if !is_mmproj {
            candidates.push(p);
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

/// Returns `true` when `path` is or contains a `GGUF` checkpoint with
/// `general.architecture == "inkling2_loop"`.
#[must_use]
pub fn is_inkling_gguf_model(path: &Path) -> bool {
    let Some(gguf_path) = resolve_primary_gguf_path(path) else {
        return false;
    };
    match GgufMappedStore::open(&gguf_path) {
        Ok(store) => store
            .architecture()
            .is_some_and(|arch| arch.eq_ignore_ascii_case(GGUF_ARCH_INKLING2_LOOP)),
        Err(err) => {
            tracing::trace!(path = %gguf_path.display(), error = %err, "Not an Inkling GGUF file");
            false
        }
    }
}

/// Returns `true` when `path` is or contains an `inkling2_loop` `SafeTensors` checkpoint.
#[must_use]
pub fn is_inkling_safetensors_model(path: &Path) -> bool {
    is_inkling_safetensors_checkpoint(path)
}

/// Returns `true` when `path` resolves to either an `inkling2_loop` `GGUF` or `SafeTensors`
/// checkpoint.
#[must_use]
pub fn is_inkling_checkpoint(path: &Path) -> bool {
    is_inkling_safetensors_model(path) || is_inkling_gguf_model(path)
}

/// Resolves `model_path` to either a validated `SafeTensors` or GGUF `inkling2_loop` source.
///
/// # Errors
/// Returns [`Error::Config`] if neither a `SafeTensors` nor a GGUF checkpoint exists at `model_path`.
pub fn resolve_inkling_checkpoint(model_path: &Path) -> Result<InklingCheckpointSource> {
    if is_inkling_safetensors_model(model_path) {
        let model_dir =
            resolve_safetensors_model_dir(model_path).unwrap_or_else(|| PathBuf::from("."));
        return Ok(InklingCheckpointSource::Safetensors {
            weight_path: model_path.to_path_buf(),
            model_dir,
        });
    }
    if let Some(gguf_path) = resolve_primary_gguf_path(model_path) {
        let model_dir = gguf_path
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        return Ok(InklingCheckpointSource::Gguf {
            gguf_path,
            model_dir,
        });
    }
    Err(Error::Config(format!(
        "No loadable inkling2_loop .gguf or SafeTensors checkpoint found at {}",
        model_path.display()
    )))
}

/// Loads the `Inkling-2` tokenizer from `tokenizer.json` next to the weights, falling back to
/// embedded `GGUF` tokenizer metadata when loading a standalone `.gguf` file.
///
/// # Errors
/// Returns [`Error`] if tokenizer loading fails.
pub fn load_inkling_tokenizer(source: &InklingCheckpointSource) -> Result<Arc<dyn Tokenizer>> {
    let model_dir = source.model_dir();
    if model_dir.join(FILE_TOKENIZER_JSON).is_file() {
        return load_tokenizer_from_dir(model_dir);
    }
    match source {
        InklingCheckpointSource::Gguf { gguf_path, .. } => load_tokenizer_from_gguf_file(gguf_path),
        InklingCheckpointSource::Safetensors { .. } => load_tokenizer_from_dir(model_dir),
    }
}

/// Collects all turn-ending EOS token IDs from the tokenizer, `generation_config.json`,
/// `config.json`, and `<|content_model_end_sampling|>` encoding.
#[must_use]
pub fn collect_eos_token_ids(model_dir: &Path, tokenizer: &dyn Tokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    if let Some(eos) = tokenizer.eos_token_id() {
        ids.push(eos);
    }
    for &extra in tokenizer.eos_token_ids() {
        if !ids.contains(&extra) {
            ids.push(extra);
        }
    }
    match tokenizer.encode(INKLING2_MODEL_END_SAMPLING, true) {
        Ok(encoded) if encoded.len() == 1 => {
            if let Some(&id) = encoded.first()
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        Ok(encoded) => {
            tracing::trace!(
                len = encoded.len(),
                "INKLING2_MODEL_END_SAMPLING did not encode to a single token"
            );
        }
        Err(err) => {
            tracing::trace!(error = %err, "Could not encode INKLING2_MODEL_END_SAMPLING");
        }
    }
    for filename in [FILE_GENERATION_CONFIG_JSON, FILE_CONFIG_JSON] {
        let path = model_dir.join(filename);
        if !path.is_file() {
            continue;
        }
        let raw = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "Could not read Inkling EOS config");
                continue;
            }
        };
        let parsed: OptionalEosConfig = match serde_json::from_str(&raw) {
            Ok(cfg) => cfg,
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "Could not parse Inkling EOS config");
                continue;
            }
        };
        match parsed.eos_token_id {
            Some(EosTokenField::Single(id)) => {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Some(EosTokenField::Multiple(list)) => {
                for id in list {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            None => {}
        }
    }
    ids
}

/// Derives a concise display model name from the checkpoint path.
#[must_use]
pub fn derive_model_name(model_path: &Path, source: &InklingCheckpointSource) -> String {
    let target = if model_path.is_dir() {
        model_path
    } else {
        source.runner_path()
    };
    target
        .file_stem()
        .or_else(|| target.file_name())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(|| DEFAULT_MODEL_NAME.to_owned(), str::to_owned)
}

/// Derives a truthful quantization label from the loaded [`InklingWeightReader`].
#[must_use]
pub const fn quant_label_for_reader(reader: &InklingWeightReader) -> &'static str {
    if reader.is_safetensors() {
        match (
            reader.nvfp4_tensor_count() > 0,
            reader.mxfp8_tensor_count() > 0,
        ) {
            (true, true) => QUANT_LABEL_ST_NVFP4_MXFP8,
            (true, false) => QUANT_LABEL_ST_NVFP4,
            (false, true) => QUANT_LABEL_ST_MXFP8,
            (false, false) => QUANT_LABEL_ST_FLOAT,
        }
    } else if reader.nvfp4_tensor_count() > 0 {
        QUANT_LABEL_GGUF_NVFP4
    } else {
        QUANT_LABEL_GGUF_LOOPED
    }
}

fn descriptor_primary_file(source: &InklingCheckpointSource) -> PathBuf {
    match source {
        InklingCheckpointSource::Gguf { gguf_path, .. } => gguf_path.clone(),
        InklingCheckpointSource::Safetensors {
            weight_path,
            model_dir,
        } => {
            if weight_path.is_file() {
                weight_path.clone()
            } else if model_dir.join(FILE_SAFETENSORS_INDEX).is_file() {
                model_dir.join(FILE_SAFETENSORS_INDEX)
            } else {
                model_dir.join(FILE_MODEL_SAFETENSORS)
            }
        }
    }
}

/// Builds a [`ModelDescriptor`] for `/api/tags`, `/v1/models`, and startup telemetry.
#[must_use]
pub fn build_descriptor(source: &InklingCheckpointSource, quant_label: &str) -> ModelDescriptor {
    let model_dir = source.model_dir();
    let primary = descriptor_primary_file(source);
    let (size_bytes, modified_at, digest) = match std::fs::metadata(&primary) {
        Ok(meta) => {
            let size = meta.len();
            let mtime = match meta.modified() {
                Ok(t) => Some(t),
                Err(err) => {
                    tracing::trace!(error = %err, "mtime unavailable for Inkling checkpoint");
                    None
                }
            };
            let name = primary
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(DEFAULT_MODEL_NAME)
                .to_owned();
            let entries = mtime.map(|modified_at| {
                [ManifestEntry {
                    relative_path: name,
                    size_bytes: size,
                    modified_at,
                }]
            });
            let dig = entries
                .as_ref()
                .and_then(|arr| match ModelDigest::from_manifest(arr) {
                    Ok(d) => Some(d),
                    Err(err) => {
                        tracing::debug!(error = %err, "failed hashing Inkling manifest digest");
                        None
                    }
                });
            ((size > 0).then_some(size), mtime, dig)
        }
        Err(err) => {
            tracing::debug!(path = %primary.display(), error = %err, "failed reading Inkling checkpoint metadata");
            (None, None, None)
        }
    };
    let license = LICENSE_CANDIDATES.iter().find_map(|name| {
        match std::fs::read_to_string(model_dir.join(name)) {
            Ok(text) => Some(text),
            Err(err) => {
                tracing::trace!(file = name, error = %err, "Inkling license file absent");
                None
            }
        }
    });
    ModelDescriptor {
        size_bytes,
        modified_at,
        digest,
        family: Some(GGUF_ARCH_INKLING2_LOOP.to_owned()),
        parameter_count: None,
        quantization: Some(quant_label.to_owned()),
        format: source.descriptor_format(),
        license,
    }
}
