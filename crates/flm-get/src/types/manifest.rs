//! Sidecar verified file records and manifest schemas (`.flm_verified.json`).
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    constants::{FILE_VERIFIED_MANIFEST, VERIFIED_MANIFEST_SCHEMA_VERSION},
    error::{HubError, Result},
    types::{ArtefactDigest, RepoTreeEntry},
};

/// Record of a previously verified file stored in `.flm_verified.json` (`L67.4.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedFileRecord {
    /// Verified file size in bytes.
    pub size: u64,
    /// Verified SHA-256 digest (populated when the file was verified via SHA-256).
    #[serde(default)]
    pub sha256: Option<String>,
    /// Verified cryptographic digest (`Sha256` or `GitBlobSha1`).
    #[serde(default)]
    pub digest: Option<ArtefactDigest>,
}

#[derive(Deserialize)]
pub(crate) struct VerifiedManifestWire {
    pub(crate) schema_version: Option<u32>,
    #[serde(default)]
    pub(crate) files: Option<BTreeMap<String, VerifiedFileRecord>>,
}

/// Unified manifest persisted as `.flm_verified.json` inside the model directory (`L67.4.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedManifest {
    /// Schema version (must equal [`VERIFIED_MANIFEST_SCHEMA_VERSION`], `1`).
    pub schema_version: u32,
    /// Map from relative file path to verified record.
    #[serde(default)]
    pub files: BTreeMap<String, VerifiedFileRecord>,
}

impl Default for VerifiedManifest {
    fn default() -> Self {
        Self {
            schema_version: VERIFIED_MANIFEST_SCHEMA_VERSION,
            files: BTreeMap::new(),
        }
    }
}

impl VerifiedManifest {
    /// Canonical filename for the verified sidecar manifest (`.flm_verified.json`).
    pub const FILE_NAME: &'static str = FILE_VERIFIED_MANIFEST;

    /// Create a new empty `VerifiedManifest` with `schema_version: 1`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a `.flm_verified.json` payload from bytes, failing loudly if `schema_version != 1` (`L67.4.6`).
    ///
    /// # Errors
    /// Returns [`HubError::VerifiedManifestSchema`] if `schema_version` is missing or not equal to `1`,
    /// or [`HubError::Json`] if the JSON syntax is malformed.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let wire: VerifiedManifestWire =
            serde_json::from_slice(bytes).map_err(|source| HubError::Json {
                context: Self::FILE_NAME.to_owned(),
                source,
            })?;
        let Some(found) = wire.schema_version else {
            return Err(HubError::VerifiedManifestSchema {
                found: 0,
                expected: VERIFIED_MANIFEST_SCHEMA_VERSION,
            });
        };
        if found != VERIFIED_MANIFEST_SCHEMA_VERSION {
            return Err(HubError::VerifiedManifestSchema {
                found,
                expected: VERIFIED_MANIFEST_SCHEMA_VERSION,
            });
        }
        let Some(files) = wire.files else {
            return Err(HubError::VerifiedManifestSchema {
                found: 0,
                expected: VERIFIED_MANIFEST_SCHEMA_VERSION,
            });
        };
        Ok(Self {
            schema_version: VERIFIED_MANIFEST_SCHEMA_VERSION,
            files,
        })
    }

    /// Parse a `.flm_verified.json` payload from a UTF-8 string, failing loudly if `schema_version != 1`.
    ///
    /// # Errors
    /// Returns [`HubError::VerifiedManifestSchema`] or [`HubError::Json`].
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        Self::from_json_bytes(json_str.as_bytes())
    }

    /// Serialize this manifest to pretty-printed JSON bytes.
    ///
    /// # Errors
    /// Returns [`HubError::Json`] if serialization fails.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec_pretty(self).map_err(|source| HubError::Json {
            context: Self::FILE_NAME.to_owned(),
            source,
        })
    }

    /// Serialize this manifest to a pretty-printed JSON string.
    ///
    /// # Errors
    /// Returns [`HubError::Json`] if serialization fails.
    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|source| HubError::Json {
            context: Self::FILE_NAME.to_owned(),
            source,
        })
    }

    /// Checks whether `entry` matches a previously verified file record in this manifest.
    #[must_use]
    pub fn is_verified(&self, entry: &RepoTreeEntry, logical_len: u64) -> bool {
        let expected_size = entry.effective_size();
        let Some(rec) = self.files.get(&entry.path) else {
            return false;
        };
        if rec.size != expected_size || logical_len != expected_size {
            return false;
        }
        let expected_digest = match entry.artefact_digest() {
            Ok(d) => d,
            Err(err) => {
                tracing::debug!(path = %entry.path, error = %err, "failed to parse expected artefact digest; treating as unverified");
                return false;
            }
        };
        if let Some(actual_digest) = &rec.digest {
            return expected_digest
                .as_hex()
                .eq_ignore_ascii_case(actual_digest.as_hex());
        }
        if let Some(actual_sha) = &rec.sha256 {
            return expected_digest.as_hex().eq_ignore_ascii_case(actual_sha);
        }
        false
    }

    /// Checks whether a stream-transposed `EXPERT_BUNDLE_PACKED` file on disk (`actual_disk_len`)
    /// matches the recorded packed size and upstream source digest in this manifest (`L180.F`).
    #[must_use]
    pub fn is_verified_stream_transposed(
        &self,
        entry: &RepoTreeEntry,
        actual_disk_len: u64,
    ) -> bool {
        let Some(rec) = self.files.get(&entry.path) else {
            return false;
        };
        if rec.size != actual_disk_len {
            return false;
        }
        let Ok(expected_digest) = entry.artefact_digest() else {
            return false;
        };
        if let Some(actual_digest) = &rec.digest {
            return expected_digest
                .as_hex()
                .eq_ignore_ascii_case(actual_digest.as_hex());
        }
        if let Some(actual_sha) = &rec.sha256 {
            return expected_digest.as_hex().eq_ignore_ascii_case(actual_sha);
        }
        false
    }

    /// Inserts a verified file record into the manifest.
    pub fn insert(&mut self, path: String, size: u64, sha256: Option<String>) {
        let digest = sha256.clone().map(ArtefactDigest::Sha256);
        self.files.insert(
            path,
            VerifiedFileRecord {
                size,
                sha256,
                digest,
            },
        );
    }

    /// Inserts a verified file record carrying an explicit [`ArtefactDigest`].
    pub fn insert_digest(&mut self, path: String, size: u64, digest: ArtefactDigest) {
        let sha256 = match &digest {
            ArtefactDigest::Sha256(h) | ArtefactDigest::GitBlobSha1(h) => Some(h.clone()),
        };
        self.files.insert(
            path,
            VerifiedFileRecord {
                size,
                sha256,
                digest: Some(digest),
            },
        );
    }

    /// Checks whether `path` of length `size_bytes` and matching `expected_digest_hex` is verified.
    #[must_use]
    pub fn is_file_verified(&self, path: &str, size_bytes: u64, expected_digest_hex: &str) -> bool {
        let Some(rec) = self.files.get(path) else {
            return false;
        };
        if rec.size != size_bytes {
            return false;
        }
        if let Some(actual_digest) = &rec.digest {
            return actual_digest
                .as_hex()
                .eq_ignore_ascii_case(expected_digest_hex);
        }
        if let Some(actual_sha) = &rec.sha256 {
            return actual_sha.eq_ignore_ascii_case(expected_digest_hex);
        }
        false
    }

    /// Returns the number of verified files recorded in this manifest.
    #[must_use]
    pub fn len(&self) -> usize {
        self.files.len()
    }

    /// Returns `true` if this manifest contains no verified file records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Records a verified file entry by path, size, and SHA-256.
    pub fn add_verified_file(
        &mut self,
        path: impl Into<String>,
        size: u64,
        sha256: impl Into<String>,
    ) {
        self.insert(path.into(), size, Some(sha256.into()));
    }
}
