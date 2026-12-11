//! Artifact manifest and sidecar resolution for coprocessor graphs (`docs/coprocessor.md` §5, TODO L22.10).

use std::{fs, path::Path};

use flm_common::ArchId;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    error::{GraphError, Result},
    source::GraphSource,
    tier::BackendId,
};

/// Requantization scheme metadata describing precision and quantization arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RequantScheme {
    /// Lossless or non-requantized weights (FP32 / FP16 pass-through).
    #[serde(rename = "none")]
    None,
    /// Symmetric 8-bit integer quantization.
    #[serde(rename = "int8_symmetric")]
    Int8Symmetric,
    /// Asymmetric 4-bit integer quantization.
    #[serde(rename = "int4_asymmetric")]
    Int4Asymmetric,
    /// Linear 16-bit floating point requantization.
    #[serde(rename = "fp16_linear")]
    Fp16Linear,
    /// 4-bit non-linear palettization (Core ML / ANE).
    #[serde(rename = "palettized_4bit")]
    Palettized4Bit,
}

impl RequantScheme {
    /// Canonical identifier string for the requantization scheme.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int8Symmetric => "int8_symmetric",
            Self::Int4Asymmetric => "int4_asymmetric",
            Self::Fp16Linear => "fp16_linear",
            Self::Palettized4Bit => "palettized_4bit",
        }
    }

    /// Returns `true` if the scheme introduces no quantization noise.
    #[must_use]
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::None | Self::Fp16Linear)
    }
}

/// Detailed quantization properties recorded in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequantMeta {
    /// High-level quantization scheme.
    pub scheme: RequantScheme,
    /// Bit width per parameter.
    pub bits: u8,
    /// Whether zero-point is centered symmetrically at zero.
    pub symmetric: bool,
    /// Data type representation for quantization scales.
    pub scale_dtype: String,
}

/// Permitted divergence tolerances for coprocessor predictions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArtifactTolerance {
    /// Minimum required top-K set agreement ratio with reference.
    pub top_k_agreement_min: f32,
    /// Maximum allowed L2 divergence norm for prediction logits.
    pub max_l2_divergence: f32,
}

/// Dimensions and layer indices for prerouter heads recorded in manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactDimensions {
    /// Input feature vector dimension ($1792$).
    pub feat_dim: usize,
    /// Intermediate hidden projection dimension ($512$).
    pub hidden_dim: usize,
    /// Number of expert logits ($128$).
    pub num_experts: usize,
    /// Layer indices containing speculative prerouter heads ($[7..=22]$).
    pub layers: Vec<usize>,
}

/// Manifest entry for an individual compiled coprocessor sidecar artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// Target execution backend.
    pub backend: BackendId,
    /// Model architecture identifier.
    pub arch: ArchId,
    /// Relative file path to the compiled AOT sidecar artifact.
    pub path: String,
    /// SHA-256 hexadecimal digest for integrity verification.
    pub sha256: String,
    /// Requantization specification used during compilation.
    pub requantization: RequantMeta,
    /// Minimum prediction tolerance thresholds.
    pub tolerance: ArtifactTolerance,
}

/// Complete manifest describing available coprocessor sidecar artifacts for a checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtifactManifest {
    /// Manifest format schema version.
    pub version: u32,
    /// Base model architecture identifier.
    pub arch: ArchId,
    /// Optional dimension specifications.
    pub dimensions: Option<ArtifactDimensions>,
    /// Collection of backend artifact entries.
    pub artifacts: Vec<ManifestEntry>,
}

impl ArtifactManifest {
    /// Constructs a new empty manifest for the specified architecture.
    #[must_use]
    pub const fn new(arch: ArchId) -> Self {
        Self {
            version: 1,
            arch,
            dimensions: None,
            artifacts: Vec::new(),
        }
    }

    /// Adds an artifact entry to the manifest.
    pub fn add_entry(&mut self, entry: ManifestEntry) {
        self.artifacts.push(entry);
    }

    /// Finds an entry matching the given backend and architecture identifier.
    #[must_use]
    pub fn find_entry(&self, backend: BackendId, arch: ArchId) -> Option<&ManifestEntry> {
        self.artifacts
            .iter()
            .find(|entry| entry.backend == backend && entry.arch == arch)
    }

    /// Deserializes a manifest from a JSON string slice.
    ///
    /// # Errors
    /// Returns [`GraphError::PayloadCorrupted`] if JSON deserialization fails.
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|err| GraphError::PayloadCorrupted {
            reason: format!("failed to parse artifact manifest: {err}"),
        })
    }

    /// Serializes the manifest into a formatted JSON string.
    ///
    /// # Errors
    /// Returns [`GraphError::PayloadCorrupted`] if JSON serialization fails.
    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|err| GraphError::PayloadCorrupted {
            reason: format!("failed to serialize artifact manifest: {err}"),
        })
    }

    /// Resolves and verifies an optional sidecar artifact on disk for the given backend and architecture.
    ///
    /// If the artifact is missing, stale, or has a SHA-256 hash mismatch, logs a warning via `tracing::warn!`
    /// and returns `None` to gracefully allow fallback to Tier 2/3.
    pub fn resolve_sidecar(
        &self,
        base_dir: &Path,
        backend: BackendId,
        arch: ArchId,
    ) -> Option<GraphSource> {
        let Some(entry) = self.find_entry(backend, arch) else {
            tracing::warn!(
                backend = %backend,
                arch = %arch,
                "Prerouter artifact for ({backend}, {arch}) not listed in manifest; falling back to Tier 2/3"
            );
            return None;
        };

        let rel_path = Path::new(&entry.path);
        let has_unsafe_component = rel_path.is_absolute()
            || rel_path.components().any(|comp| {
                matches!(
                    comp,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            });
        if has_unsafe_component {
            tracing::warn!(
                path = %entry.path,
                "Prerouter artifact path '{}' contains path traversal or absolute component; falling back to Tier 2/3",
                entry.path
            );
            return None;
        }

        let file_path = base_dir.join(rel_path);
        let bytes = match fs::read(&file_path) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(
                    path = %file_path.display(),
                    error = %err,
                    "Prerouter artifact file '{}' missing or unreadable: {err}; falling back to Tier 2/3",
                    file_path.display()
                );
                return None;
            }
        };

        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let digest = hasher.finalize();
        let computed_hex = hex_encode(&digest);

        if !computed_hex.eq_ignore_ascii_case(&entry.sha256) {
            tracing::warn!(
                expected = %entry.sha256,
                actual = %computed_hex,
                "Prerouter artifact SHA-256 mismatch for ({backend}, {arch}): expected {}, got {}; falling back to Tier 2/3",
                entry.sha256,
                computed_hex
            );
            return None;
        }

        Some(GraphSource::from_bytes(bytes))
    }
}

/// Helper function to compute lowercase hexadecimal representation of a byte slice.
fn hex_encode(bytes: &[u8]) -> String {
    const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0F);
        if let (Some(&c1), Some(&c2)) = (HEX_CHARS.get(hi), HEX_CHARS.get(lo)) {
            s.push(c1 as char);
            s.push(c2 as char);
        }
    }
    s
}

/// Convenience loader that reads manifest and resolves sidecar from a directory.
pub fn load_manifest_and_resolve_sidecar(
    model_dir: &Path,
    manifest_name: &str,
    backend: BackendId,
    arch: ArchId,
) -> Option<GraphSource> {
    let manifest_path = model_dir.join(manifest_name);
    let json = match fs::read_to_string(&manifest_path) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(
                path = %manifest_path.display(),
                error = %err,
                "Prerouter manifest file '{}' missing or unreadable: {err}; falling back to Tier 2/3",
                manifest_path.display()
            );
            return None;
        }
    };

    let manifest = match ArtifactManifest::from_json_str(&json) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(
                path = %manifest_path.display(),
                error = %err,
                "Prerouter manifest in '{}' is corrupted: {err}; falling back to Tier 2/3",
                manifest_path.display()
            );
            return None;
        }
    };

    manifest.resolve_sidecar(model_dir, backend, arch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requant_scheme_as_str_and_lossless() {
        assert_eq!(RequantScheme::None.as_str(), "none");
        assert!(RequantScheme::None.is_lossless());
        assert_eq!(RequantScheme::Int8Symmetric.as_str(), "int8_symmetric");
        assert!(!RequantScheme::Int8Symmetric.is_lossless());
        assert_eq!(RequantScheme::Int4Asymmetric.as_str(), "int4_asymmetric");
        assert!(!RequantScheme::Int4Asymmetric.is_lossless());
        assert_eq!(RequantScheme::Fp16Linear.as_str(), "fp16_linear");
        assert!(RequantScheme::Fp16Linear.is_lossless());
        assert_eq!(RequantScheme::Palettized4Bit.as_str(), "palettized_4bit");
        assert!(!RequantScheme::Palettized4Bit.is_lossless());
    }

    #[test]
    fn resolve_sidecar_rejects_path_traversal_and_absolute_paths() {
        let mut manifest = ArtifactManifest::new(ArchId::QWEN35_MOE);
        manifest.add_entry(ManifestEntry {
            backend: BackendId::Hexagon,
            arch: ArchId::QWEN35_MOE,
            path: "../outside.bin".to_owned(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(), // FIXTURE-DIGEST: SHA-256 test fixture digest of empty payload
            requantization: RequantMeta {
                scheme: RequantScheme::Int8Symmetric,
                bits: 8,
                symmetric: true,
                scale_dtype: "fp16".to_owned(),
            },
            tolerance: ArtifactTolerance {
                top_k_agreement_min: 0.9,
                max_l2_divergence: 0.1,
            },
        });
        manifest.add_entry(ManifestEntry {
            backend: BackendId::CoreMl,
            arch: ArchId::QWEN35_MOE,
            path: "/etc/passwd".to_owned(),
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(), // FIXTURE-DIGEST: SHA-256 test fixture digest of empty payload
            requantization: RequantMeta {
                scheme: RequantScheme::Fp16Linear,
                bits: 16,
                symmetric: true,
                scale_dtype: "fp16".to_owned(),
            },
            tolerance: ArtifactTolerance {
                top_k_agreement_min: 0.9,
                max_l2_divergence: 0.1,
            },
        });

        let base_dir = std::env::temp_dir();
        assert!(
            manifest
                .resolve_sidecar(&base_dir, BackendId::Hexagon, ArchId::QWEN35_MOE)
                .is_none()
        );
        assert!(
            manifest
                .resolve_sidecar(&base_dir, BackendId::CoreMl, ArchId::QWEN35_MOE)
                .is_none()
        );
    }
}
