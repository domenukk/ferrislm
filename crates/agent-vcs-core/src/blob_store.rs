//! Content-addressed SHA-256 blob references (`BlobRef`), tree manifests (`TreeManifest`),
//! and canonical Merkle tree digest calculation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Subpath under `.jj/repo/store` where content-addressed file blobs are stored once by SHA-256.
pub const JJ_STORE_BLOBS_DIR_SUBPATH: &str = ".jj/repo/store/blobs";

/// Content-addressed reference to an immutable file blob stored by SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlobRef {
    /// 64-character lowercase SHA-256 hex digest of the raw file bytes.
    pub sha256: String,
    /// Uncompressed file size in bytes.
    pub size_bytes: u64,
}

impl BlobRef {
    /// Computes a [`BlobRef`] from a raw file byte slice.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let sha256 = compute_sha256_hex(bytes);
        let size_bytes = match u64::try_from(bytes.len()) {
            Ok(len) => len,
            Err(err) => {
                tracing::debug!(error = %err, "blob byte slice length overflowed u64");
                u64::MAX
            }
        };
        Self { sha256, size_bytes }
    }
}

/// Lightweight content-addressed tree manifest mapping normalized workspace path to [`BlobRef`].
///
/// Unlike inline `BTreeMap<String, Vec<u8>>` JSON trees, [`TreeManifest`] stores only the
/// 64-char SHA-256 digest and byte size per file while deduplicating raw file bytes across
/// commits and checkpoints in `.jj/repo/store/blobs/<sha256>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeManifest {
    /// Canonical SHA-256 hex digest over all `(path, blob_sha256)` pairs.
    pub tree_digest: String,
    /// Sorted map of workspace path to content-addressed [`BlobRef`].
    pub entries: BTreeMap<String, BlobRef>,
}

impl TreeManifest {
    /// Constructs a [`TreeManifest`] from a map of `path -> raw_bytes`.
    #[must_use]
    pub fn from_file_map<V: AsRef<[u8]>>(files: &BTreeMap<String, V>) -> Self {
        let tree_digest = compute_tree_digest(files);
        let entries = files
            .iter()
            .map(|(path, bytes)| (path.clone(), BlobRef::from_bytes(bytes.as_ref())))
            .collect();
        Self {
            tree_digest,
            entries,
        }
    }
}

/// Computes the 64-character lowercase SHA-256 hex digest of `bytes`.
#[must_use]
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Computes a deterministic SHA-256 hex digest over sorted `(path, content)` entries.
#[must_use]
pub fn compute_tree_digest<V: AsRef<[u8]>>(files: &BTreeMap<String, V>) -> String {
    let mut hasher = Sha256::new();
    for (path, bytes) in files {
        let raw = bytes.as_ref();
        hasher.update(path.as_bytes());
        hasher.update(b"\0");
        let len_u64 = match u64::try_from(raw.len()) {
            Ok(len) => len,
            Err(err) => {
                tracing::debug!(error = %err, "tree entry byte slice length overflowed u64");
                u64::MAX
            }
        };
        hasher.update(len_u64.to_le_bytes());
        hasher.update(raw);
    }
    hex::encode(hasher.finalize())
}
