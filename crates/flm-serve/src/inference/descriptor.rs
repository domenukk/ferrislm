//! Typed on-disk model metadata for `/api/tags` and `/api/show` (`L84.E.3`).
//!
//! [`ModelDescriptor`] is computed ONCE at startup by the engine-backed
//! [`crate::InferenceBackend`] from the resolved model directory and served unchanged
//! afterwards. Every field the backend cannot establish is `None` — there are no default
//! sizes, digests, parameter counts or quantization labels anywhere in the serving layer.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use flm_common::RawConfig;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::names;

/// Field separator inside one manifest line hashed by [`ModelDigest::from_manifest`].
const MANIFEST_FIELD_SEPARATOR: char = '\n';
/// Separator between the seconds and nanoseconds parts of a manifest mtime.
const MANIFEST_MTIME_SEPARATOR: char = '.';
/// Component separator of manifest-relative paths (normalised to `/` on every platform so the
/// digest does not depend on the host's native separator).
const MANIFEST_PATH_SEPARATOR: &str = "/";

/// Storage format of the served checkpoint, derived from the files present in the model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// One or more `*.safetensors` shards.
    Safetensors,
}

impl ModelFormat {
    /// Ollama wire name rendered into `details.format`.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Safetensors => names::MODEL_FORMAT_SAFETENSORS,
        }
    }
}

/// One regular file of the model directory, as hashed into [`ModelDigest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    /// Path relative to the model directory, `/`-separated.
    pub relative_path: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Last modification time.
    pub modified_at: SystemTime,
}

/// Content-addressed identity of a model directory.
///
/// Definition: SHA-256 over the manifest of the directory's regular files sorted by relative
/// path, where each entry contributes `<relative path>\n<size bytes>\n<mtime secs>.<mtime nanos>\n`.
/// Weights are deliberately NOT hashed (they are gigabytes); the digest still changes whenever a
/// file is added, removed, resized or rewritten, which is what `ollama list` / `ollama show`
/// consumers use it for. It is rendered on the wire as `sha256:<64 lowercase hex>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDigest(String);

impl ModelDigest {
    /// Compute the digest of `entries` (sorted by relative path first, so the result does not
    /// depend on directory iteration order).
    ///
    /// # Errors
    /// Returns [`ModelDescriptorError::MtimeBeforeEpoch`] if any entry's mtime precedes the UNIX epoch.
    pub fn from_manifest(entries: &[ManifestEntry]) -> Result<Self, ModelDescriptorError> {
        use std::fmt::Write as _;
        let mut sorted: Vec<&ManifestEntry> = entries.iter().collect();
        sorted.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        let mut hasher = Sha256::new();
        for entry in sorted {
            let mtime = entry
                .modified_at
                .duration_since(UNIX_EPOCH)
                .map_err(|source| ModelDescriptorError::MtimeBeforeEpoch {
                    path: PathBuf::from(&entry.relative_path),
                    source,
                })?;
            let line = format!(
                "{}{MANIFEST_FIELD_SEPARATOR}{}{MANIFEST_FIELD_SEPARATOR}{}{MANIFEST_MTIME_SEPARATOR}{}{MANIFEST_FIELD_SEPARATOR}",
                entry.relative_path,
                entry.size_bytes,
                mtime.as_secs(),
                mtime.subsec_nanos()
            );
            hasher.update(line.as_bytes());
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(digest.len() * 2);
        for &byte in &digest {
            if let Err(err) = write!(hex, "{byte:02x}") {
                tracing::debug!(error = %err, "hex digest byte formatting failed");
            }
        }
        Ok(Self(hex))
    }

    /// The 64-character lowercase hex digest without prefix.
    #[must_use]
    pub fn as_hex(&self) -> &str {
        &self.0
    }

    /// The wire rendering `sha256:<hex>`.
    #[must_use]
    pub fn to_wire_string(&self) -> String {
        format!("{}{}", names::DIGEST_PREFIX_SHA256, self.0)
    }
}

/// Typed metadata of the served model. Every field the backend cannot establish is `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    /// Sum of the sizes of all regular files in the model directory.
    pub size_bytes: Option<u64>,
    /// Newest modification time among the model directory's regular files.
    pub modified_at: Option<SystemTime>,
    /// Manifest digest of the model directory (see [`ModelDigest`]).
    pub digest: Option<ModelDigest>,
    /// Architecture family: `config.json` `model_type`, else its first `architectures` entry.
    pub family: Option<String>,
    /// Total parameter count. Currently always `None`: no crate exposes a topology → parameter
    /// count helper, and counting stored tensor elements would under-report packed quantized weights.
    pub parameter_count: Option<u64>,
    /// Quantization label rendered from `config.json` `quantization` (`<mode>-<bits>bit`).
    pub quantization: Option<String>,
    /// Storage format derived from the weight files present.
    pub format: Option<ModelFormat>,
    /// Verbatim contents of the first `LICENSE` / `LICENSE.txt` / `LICENSE.md` found.
    pub license: Option<String>,
}

/// Failure while deriving a [`ModelDescriptor`] from a model directory.
#[derive(Debug, thiserror::Error)]
pub enum ModelDescriptorError {
    /// The directory (or a subdirectory) could not be listed.
    #[error("cannot list model directory {path}: {source}")]
    ReadDir {
        /// Directory that failed to list.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A file's metadata could not be read.
    #[error("cannot read metadata of {path}: {source}")]
    Metadata {
        /// File whose metadata failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A file's mtime precedes the UNIX epoch and cannot be hashed.
    #[error("modification time of {path} precedes the UNIX epoch: {source}")]
    MtimeBeforeEpoch {
        /// Offending file.
        path: PathBuf,
        /// Underlying clock error (carries the distance before the epoch).
        #[source]
        source: std::time::SystemTimeError,
    },
    /// A walked file is not located below the model directory (cannot happen for a plain
    /// recursive walk; surfaced as an error rather than hashing an absolute path).
    #[error("{path} is not below model directory {root}: {source}")]
    OutsideRoot {
        /// The file that could not be made relative.
        path: PathBuf,
        /// The model directory used as the manifest root.
        root: PathBuf,
        /// Underlying prefix-strip error.
        #[source]
        source: std::path::StripPrefixError,
    },
    /// The directory contains no regular files at all.
    #[error("model directory {path} contains no regular files")]
    Empty {
        /// The empty directory.
        path: PathBuf,
    },
    /// `config.json` exists but is malformed.
    #[error("cannot parse {path}: {source}")]
    Config {
        /// The malformed configuration file.
        path: PathBuf,
        /// Underlying parse error.
        #[source]
        source: flm_common::Error,
    },
    /// The `quantization` object in `config.json` is not a `QuantConfig`.
    #[error("malformed `{key}` object in {path}: {source}", key = names::CONFIG_KEY_QUANTIZATION)]
    Quantization {
        /// The configuration file holding the malformed object.
        path: PathBuf,
        /// Underlying deserialization error.
        #[source]
        source: serde_json::Error,
    },
    /// A license file exists but could not be read.
    #[error("cannot read license file {path}: {source}")]
    License {
        /// The unreadable license file.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
}

impl ModelDescriptor {
    /// A descriptor for a backend that cannot see any model files (remote/peer adapters,
    /// test doubles): every field is `None`.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            size_bytes: None,
            modified_at: None,
            digest: None,
            family: None,
            parameter_count: None,
            quantization: None,
            format: None,
            license: None,
        }
    }

    /// Fallback manifest filename when a single-file checkpoint path has no terminal `file_name()`.
    const SINGLE_FILE_FALLBACK_NAME: &str = "model";

    /// Derive the descriptor from `model_dir` (a checkpoint directory or a direct single-file
    /// `.gguf` path): file sizes, newest mtime, manifest digest, weight format, and (when
    /// `config.json` is present) family and quantization.
    ///
    /// # Errors
    /// Returns [`ModelDescriptorError`] if the path cannot be inspected, is empty, or an
    /// existing `config.json` / license file is malformed or unreadable.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, ModelDescriptorError> {
        let mut entries = Vec::new();
        let metadata_dir = match std::fs::metadata(model_dir) {
            Ok(metadata) if metadata.is_file() => {
                let modified_at =
                    metadata
                        .modified()
                        .map_err(|source| ModelDescriptorError::Metadata {
                            path: model_dir.to_path_buf(),
                            source,
                        })?;
                let relative_path = model_dir.file_name().map_or_else(
                    || Self::SINGLE_FILE_FALLBACK_NAME.to_owned(),
                    |name| name.to_string_lossy().into_owned(),
                );
                entries.push(ManifestEntry {
                    relative_path,
                    size_bytes: metadata.len(),
                    modified_at,
                });
                model_dir.parent().unwrap_or(model_dir)
            }
            _ => {
                collect_manifest(model_dir, model_dir, &mut entries)?;
                model_dir
            }
        };
        if entries.is_empty() {
            return Err(ModelDescriptorError::Empty {
                path: model_dir.to_path_buf(),
            });
        }
        let size_bytes = entries
            .iter()
            .fold(0_u64, |acc, e| acc.saturating_add(e.size_bytes));
        let modified_at = entries.iter().map(|e| e.modified_at).max();
        let digest = ModelDigest::from_manifest(&entries)?;
        let format = entries
            .iter()
            .any(|e| {
                Path::new(&e.relative_path)
                    .extension()
                    .is_some_and(|ext| ext == names::WEIGHT_EXT_SAFETENSORS)
            })
            .then_some(ModelFormat::Safetensors);
        let (family, quantization) = read_config_metadata(metadata_dir)?;
        let license = read_license(metadata_dir)?;
        Ok(Self {
            size_bytes: Some(size_bytes),
            modified_at,
            digest: Some(digest),
            family,
            parameter_count: None,
            quantization,
            format,
            license,
        })
    }
}

/// Recursively collect regular files below `dir` as manifest entries relative to `root`.
/// Symlinked files are followed (Hugging Face caches store weights as symlinks); symlinked
/// directories are not, to rule out cycles.
fn collect_manifest(
    root: &Path,
    dir: &Path,
    out: &mut Vec<ManifestEntry>,
) -> Result<(), ModelDescriptorError> {
    let read_dir = std::fs::read_dir(dir).map_err(|source| ModelDescriptorError::ReadDir {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry_res in read_dir {
        let entry = entry_res.map_err(|source| ModelDescriptorError::ReadDir {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let entry_type = entry
            .file_type()
            .map_err(|source| ModelDescriptorError::Metadata {
                path: path.clone(),
                source,
            })?;
        if entry_type.is_dir() {
            collect_manifest(root, &path, out)?;
            continue;
        }
        let metadata =
            std::fs::metadata(&path).map_err(|source| ModelDescriptorError::Metadata {
                path: path.clone(),
                source,
            })?;
        if !metadata.is_file() {
            continue;
        }
        let modified_at = metadata
            .modified()
            .map_err(|source| ModelDescriptorError::Metadata {
                path: path.clone(),
                source,
            })?;
        let relative_path = path
            .strip_prefix(root)
            .map_err(|source| ModelDescriptorError::OutsideRoot {
                path: path.clone(),
                root: root.to_path_buf(),
                source,
            })?
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<String>>()
            .join(MANIFEST_PATH_SEPARATOR);
        out.push(ManifestEntry {
            relative_path,
            size_bytes: metadata.len(),
            modified_at,
        });
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct DescriptorLayerQuantWire {
    #[serde(default)]
    bits: Option<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DescriptorQuantOverrideEntry {
    Layer(DescriptorLayerQuantWire),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
struct DescriptorQuantWire {
    bits: u8,
    #[serde(default)]
    mode: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, DescriptorQuantOverrideEntry>,
}

fn format_quantization_label(quant: &DescriptorQuantWire) -> String {
    let mode = quant
        .mode
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(names::QUANTIZATION_DEFAULT_MODE_AFFINE);
    let has_mixed_bits = quant.extra.values().any(|entry| match entry {
        DescriptorQuantOverrideEntry::Layer(layer) => layer
            .bits
            .is_some_and(|override_bits| override_bits != quant.bits),
        DescriptorQuantOverrideEntry::Other(_) => false,
    });
    let mixed_suffix = if has_mixed_bits {
        names::QUANTIZATION_LEVEL_MIXED_SUFFIX
    } else {
        ""
    };
    format!(
        "{mode}{}{}{}{mixed_suffix}",
        names::QUANTIZATION_LEVEL_SEPARATOR,
        quant.bits,
        names::QUANTIZATION_LEVEL_BIT_SUFFIX,
    )
}

/// Read `(family, quantization)` from `config.json` when present.
fn read_config_metadata(
    model_dir: &Path,
) -> Result<(Option<String>, Option<String>), ModelDescriptorError> {
    let config_path = model_dir.join(names::MODEL_FILE_CONFIG_JSON);
    if !config_path.is_file() {
        return Ok((None, None));
    }
    let raw =
        RawConfig::from_file(&config_path).map_err(|source| ModelDescriptorError::Config {
            path: config_path.clone(),
            source,
        })?;
    let family = raw
        .model_type
        .clone()
        .or_else(|| raw.architectures.first().cloned());
    let quant_value = raw
        .raw
        .get(names::CONFIG_KEY_QUANTIZATION)
        .or_else(|| raw.raw.get(names::CONFIG_KEY_QUANTIZATION_CONFIG));
    let quantization = match quant_value {
        Some(value) => {
            let quant: DescriptorQuantWire =
                serde_json::from_value(value.clone()).map_err(|source| {
                    ModelDescriptorError::Quantization {
                        path: config_path.clone(),
                        source,
                    }
                })?;
            Some(format_quantization_label(&quant))
        }
        None => None,
    };
    Ok((family, quantization))
}

/// Read the first license file present in `model_dir`, if any.
fn read_license(model_dir: &Path) -> Result<Option<String>, ModelDescriptorError> {
    for name in names::MODEL_LICENSE_FILE_NAMES {
        let path = model_dir.join(name);
        if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .map_err(|source| ModelDescriptorError::License { path, source })?;
            return Ok(Some(text));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn entry(path: &str, size: u64, secs: u64) -> ManifestEntry {
        ManifestEntry {
            relative_path: path.to_owned(),
            size_bytes: size,
            modified_at: UNIX_EPOCH + Duration::from_secs(secs),
        }
    }

    #[test]
    fn digest_is_order_independent_and_size_sensitive() {
        let a = vec![entry("a.bin", 10, 100), entry("b.bin", 20, 200)];
        let b = vec![entry("b.bin", 20, 200), entry("a.bin", 10, 100)];
        let c = vec![entry("a.bin", 11, 100), entry("b.bin", 20, 200)];
        let da = ModelDigest::from_manifest(&a).expect("digest a");
        let db = ModelDigest::from_manifest(&b).expect("digest b");
        let dc = ModelDigest::from_manifest(&c).expect("digest c");
        assert_eq!(da, db);
        assert_ne!(da, dc);
        assert_eq!(da.as_hex().len(), 64);
        assert!(da.to_wire_string().starts_with(names::DIGEST_PREFIX_SHA256));
    }

    #[test]
    fn unknown_descriptor_has_no_values() {
        let d = ModelDescriptor::unknown();
        assert!(d.size_bytes.is_none());
        assert!(d.modified_at.is_none());
        assert!(d.digest.is_none());
        assert!(d.family.is_none());
        assert!(d.parameter_count.is_none());
        assert!(d.quantization.is_none());
        assert!(d.format.is_none());
        assert!(d.license.is_none());
    }

    #[test]
    fn descriptor_quantization_handles_missing_mode_fallback_and_mixed_overrides() {
        let base_dir =
            std::env::temp_dir().join(format!("flm_test_descriptor_quant_{}", std::process::id()));
        let cases = [
            (
                "missing_mode",
                r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":128,"quantization":{"group_size":64,"bits":6}}"#,
                Some("affine-6bit"),
            ),
            (
                "mixed_precision",
                r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":128,"quantization":{"group_size":64,"bits":4,"mode":"affine","lm_head":{"group_size":64,"bits":8,"mode":"affine"}}}"#,
                Some("affine-4bit-mixed"),
            ),
            (
                "quantization_config_fallback",
                r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":128,"quantization_config":{"group_size":64,"bits":4,"model.embed_tokens":{"bits":8,"group_size":64}}}"#,
                Some("affine-4bit-mixed"),
            ),
        ];
        for (name, cfg_json, expected_quant) in cases {
            let dir = base_dir.join(name);
            std::fs::create_dir_all(&dir).expect("create test model dir");
            std::fs::write(dir.join(names::MODEL_FILE_CONFIG_JSON), cfg_json)
                .expect("write config.json");
            let desc = ModelDescriptor::from_model_dir(&dir).expect("read descriptor");
            assert_eq!(desc.quantization.as_deref(), expected_quant, "case={name}");
        }
        std::fs::remove_dir_all(&base_dir).expect("cleanup descriptor test dir");
    }

    #[test]
    fn descriptor_supports_single_file_gguf_checkpoint_path() {
        let dir = std::env::temp_dir().join(format!(
            "flm_test_descriptor_single_gguf_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create single gguf test dir");
        let gguf_path = dir.join("d1-Omni-2B-Q8_0.gguf");
        let payload = b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        std::fs::write(&gguf_path, payload).expect("write dummy gguf");
        let desc =
            ModelDescriptor::from_model_dir(&gguf_path).expect("descriptor from single gguf file");
        assert_eq!(desc.size_bytes, Some(payload.len() as u64));
        assert!(desc.digest.is_some());
        assert!(desc.format.is_none());
        std::fs::remove_dir_all(&dir).expect("cleanup single gguf test dir");
    }
}
