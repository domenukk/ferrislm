//! Repository tree entries, Git LFS pointer structures, and revision API responses.
use serde::{Deserialize, Serialize};

use crate::{
    error::{HubError, Result},
    types::ArtefactDigest,
};

/// Validates that a repository-relative file path contains no path traversal sequences or unsafe characters.
///
/// # Errors
/// Returns [`HubError::PathTraversal`] if validation fails.
pub fn validate_relative_path(path: &str) -> Result<()> {
    flm_common::hf_manifest::validate_relative_path(path).map_err(|_err| HubError::PathTraversal {
        path: path.to_owned(),
    })
}

/// Git LFS pointer metadata returned by the Hugging Face tree or revision (`?blobs=true`) API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LfsPointer {
    /// Expected SHA-256 hex digest of the LFS object (`oid` in Tree API, `sha256` in Revision `?blobs=true` API).
    #[serde(alias = "sha256")]
    pub oid: String,
    /// Actual byte size of the LFS object.
    pub size: u64,
    /// Optional size of the pointer text file itself.
    #[serde(rename = "pointerSize", default)]
    pub pointer_size: Option<u64>,
}

/// Discriminator for entries in a repository file tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TreeEntryType {
    /// Regular file or Git LFS object.
    File,
    /// Subdirectory.
    Directory,
    /// Unknown or submodule entry type.
    #[serde(other)]
    Other,
}

const fn default_tree_entry_type() -> TreeEntryType {
    TreeEntryType::File
}

/// A single entry returned by `/api/models/{owner}/{name}/tree/{rev}?recursive=true`
/// or `/api/models/{owner}/{name}/revision/{rev}?blobs=true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoTreeEntry {
    /// Entry type (`file` or `directory`; defaults to `file` for revision `siblings[]`).
    #[serde(rename = "type", default = "default_tree_entry_type")]
    pub entry_type: TreeEntryType,
    /// Git blob SHA-1 OID (`oid` in Tree API, `blobId` in Revision API).
    #[serde(default, alias = "blobId")]
    pub oid: String,
    /// File size in bytes (for LFS files, the full LFS payload size).
    #[serde(default)]
    pub size: u64,
    /// Relative path inside the repository (`path` in Tree API, `rfilename` in Revision API).
    #[serde(alias = "rfilename")]
    pub path: String,
    /// Git LFS metadata if this file is stored in LFS.
    #[serde(default)]
    pub lfs: Option<LfsPointer>,
}

impl RepoTreeEntry {
    /// Returns the expected SHA-256 hex digest if this file is stored in Git LFS.
    #[must_use]
    pub fn expected_sha256(&self) -> Option<&str> {
        self.lfs.as_ref().map(|l| l.oid.as_str())
    }

    /// Returns the effective file size in bytes, falling back to `lfs.size` when top-level `size` is 0.
    #[must_use]
    pub fn effective_size(&self) -> u64 {
        if self.size > 0 {
            self.size
        } else {
            self.lfs.as_ref().map_or(0, |l| l.size)
        }
    }

    /// Resolves the mandatory [`ArtefactDigest`] (`Sha256` for LFS, `GitBlobSha1` for non-LFS git blobs) (`L67.4.2`).
    ///
    /// # Errors
    /// Returns [`HubError::UndigestedArtefact`] if neither an LFS SHA-256 nor a git blob SHA-1 is present and valid.
    pub fn artefact_digest(&self) -> Result<ArtefactDigest> {
        if let Some(lfs) = &self.lfs
            && !lfs.oid.trim().is_empty()
        {
            let digest = ArtefactDigest::Sha256(lfs.oid.trim().to_owned());
            digest.validate(&self.path)?;
            return Ok(digest);
        }
        if !self.oid.trim().is_empty() {
            let trimmed_oid = self.oid.trim();
            let digest = if trimmed_oid.len() == 64 {
                ArtefactDigest::Sha256(trimmed_oid.to_owned())
            } else {
                ArtefactDigest::GitBlobSha1(trimmed_oid.to_owned())
            };
            digest.validate(&self.path)?;
            return Ok(digest);
        }
        Err(HubError::UndigestedArtefact {
            path: self.path.clone(),
        })
    }
}

/// Response wrapper for `/api/models/{owner}/{name}/revision/{rev}?blobs=true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionApiResponse {
    /// Canonical repository identifier (`owner/name`).
    #[serde(default)]
    pub id: String,
    /// Commit SHA for the revision.
    #[serde(default)]
    pub sha: Option<String>,
    /// File entries in `siblings[]`.
    #[serde(default)]
    pub siblings: Vec<RepoTreeEntry>,
}

const SAFETENSORS_EXT: &str = ".safetensors";
const EXCLUDED_EXPORT_SUBDIRS: &[&str] = &["onnx/", "openvino/", "coreml/", "tflite/"];
const REDUNDANT_GGUF_SUBDIR_PREFIX: &str = "gguf/";
const EXCLUDED_NON_FLM_EXTENSIONS: &[&str] = &[
    ".onnx",
    ".onnx_data",
    ".tflite",
    ".mlmodel",
    ".mlpackage",
    ".h5",
    ".msgpack",
    ".ot",
];
const DUPLICATE_WEIGHT_EXTENSIONS_WHEN_SAFETENSORS: &[&str] = &[".bin", ".pt", ".pth"];

fn is_redundant_repo_artifact(path: &str, has_safetensors: bool) -> bool {
    let lower = path.to_ascii_lowercase();
    if EXCLUDED_EXPORT_SUBDIRS
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return true;
    }
    if has_safetensors && lower.starts_with(REDUNDANT_GGUF_SUBDIR_PREFIX) {
        return true;
    }
    if EXCLUDED_NON_FLM_EXTENSIONS
        .iter()
        .any(|ext| lower.ends_with(ext))
    {
        return true;
    }
    if has_safetensors
        && DUPLICATE_WEIGHT_EXTENSIONS_WHEN_SAFETENSORS
            .iter()
            .any(|ext| lower.ends_with(ext))
    {
        return true;
    }
    false
}

/// Parse either a Tree API array (`[RepoTreeEntry, ...]`) or a Revision API object (`{ "siblings": [...] }`),
/// normalizing `size` from `lfs.size` and validating paths and digests (`L67.4.2`).
///
/// # Errors
/// Returns [`HubError`] if JSON decoding fails, a path contains traversal, or an entry lacks a valid digest.
pub fn parse_repo_tree_or_revision_json(bytes: &[u8], context: &str) -> Result<Vec<RepoTreeEntry>> {
    let raw_entries: Vec<RepoTreeEntry> = match serde_json::from_slice::<Vec<RepoTreeEntry>>(bytes)
    {
        Ok(list) => list,
        Err(tree_err) => {
            tracing::debug!(context, error = %tree_err, "JSON payload is not a direct RepoTreeEntry array; attempting RevisionApiResponse fallback");
            let rev_obj: RevisionApiResponse =
                serde_json::from_slice(bytes).map_err(|source| HubError::Json {
                    context: context.to_owned(),
                    source,
                })?;
            rev_obj.siblings
        }
    };

    let has_safetensors = raw_entries.iter().any(|entry| {
        entry.entry_type == TreeEntryType::File
            && entry.path.to_ascii_lowercase().ends_with(SAFETENSORS_EXT)
    });

    let mut files = Vec::new();
    for mut entry in raw_entries {
        if entry.entry_type != TreeEntryType::File {
            continue;
        }
        validate_relative_path(&entry.path)?;
        if is_redundant_repo_artifact(&entry.path, has_safetensors) {
            continue;
        }
        entry.size = entry.effective_size();
        let digest = entry.artefact_digest()?;
        digest.validate(&entry.path)?;
        files.push(entry);
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}
