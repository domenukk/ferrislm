//! Types and specifications for `HuggingFace` Hub integration (`L66.2`).

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use serde::{Deserialize, Serialize};

use crate::{
    download::DownloadManager, error::Result, manifest::VerifiedManifest,
    opfs_handle::OpfsSyncHandle, storage::OpfsHandleMultiplexer,
};

/// Default `HuggingFace` Hub base URL.
pub const DEFAULT_HF_HUB_BASE_URL: &str = "https://huggingface.co";

/// Default Git revision on `HuggingFace` Hub.
pub const DEFAULT_HF_REVISION: &str = "main";

/// Separator used to flatten `<org>/<repo>/<rfilename>` into OPFS filenames.
pub const OPFS_PATH_SEPARATOR: &str = "__";

/// Quantization scheme tag stored in synthesized `HuggingFace` Hub manifests.
pub const HF_HUB_QUANT_SCHEME: &str = "hf_hub";

/// OPFS metadata file tracking cached `HuggingFace` repositories.
pub const HF_CACHED_MODELS_INDEX_FILE: &str = ".flm_hf_cached_models.json";

pub use flm_common::hf_manifest::{
    EXCLUDED_OPTIMIZER_SUBSTR, EXCLUDED_RNG_STATE_SUBSTR, EXCLUDED_SCALER_SUBSTR,
    EXCLUDED_SCHEDULER_SUBSTR, EXCLUDED_TRAINING_ARGS_SUBSTR, EXT_SAFETENSORS,
    FILE_CHAT_TEMPLATE_JINJA, FILE_CONFIG_JSON, FILE_GENERATION_CONFIG_JSON,
    FILE_SAFETENSORS_INDEX_JSON, FILE_TOKENIZER_CONFIG_JSON, FILE_TOKENIZER_JSON,
    PATH_TRAVERSAL_SUBSTR, SHA256_HEX_LENGTH,
};

#[cfg(target_arch = "wasm32")]
pub(crate) const HTTP_METHOD_GET: &str = "GET";
#[cfg(target_arch = "wasm32")]
pub(crate) const HEADER_ACCEPT: &str = "Accept";
#[cfg(target_arch = "wasm32")]
pub(crate) const MIME_APPLICATION_JSON: &str = "application/json";
#[cfg(target_arch = "wasm32")]
pub(crate) const HEADER_AUTHORIZATION: &str = "Authorization";
#[cfg(target_arch = "wasm32")]
pub(crate) const BEARER_PREFIX: &str = "Bearer ";
#[cfg(target_arch = "wasm32")]
pub(crate) const HEADER_RANGE: &str = "Range";
#[cfg(target_arch = "wasm32")]
pub(crate) const HEADER_IF_RANGE: &str = "If-Range";
#[cfg(target_arch = "wasm32")]
pub(crate) const HTTP_STATUS_OK: u16 = 200;
#[cfg(target_arch = "wasm32")]
pub(crate) const HTTP_STATUS_PARTIAL_CONTENT: u16 = 206;

/// Custom API metadata fetcher seam for deterministic native testing.
pub type ApiFetcherFn = dyn Fn(&HfRepoSpec) -> Result<String> + Send + Sync;

/// Custom ranged byte fetcher seam `(url, start_offset, hf_token) -> bytes` for deterministic native testing.
pub type ByteFetcherFn = dyn Fn(&str, u64, Option<&str>) -> Result<Vec<u8>> + Send + Sync;

fn split_repo_and_quant_suffix(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim().trim_matches('/');
    if !trimmed.contains("://")
        && let Some((repo_part, quant_part)) = trimmed.split_once(':')
        && repo_part.contains('/')
        && !quant_part.contains('/')
    {
        let quant_clean = quant_part.trim();
        if !quant_clean.is_empty() {
            return (repo_part.trim_matches('/'), Some(quant_clean));
        }
        return (repo_part.trim_matches('/'), None);
    }
    (trimmed, None)
}

/// Specification of a `HuggingFace` Hub repository to resolve and download (`L66.2`, `L191.B`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfRepoSpec {
    /// Repository identifier (`<org>/<repo>` or `<org>/<repo>:<QUANT>`).
    pub repo_id: String,
    /// Branch, tag, or commit hash (defaults to `"main"`).
    pub revision: String,
    /// Optional `HuggingFace` bearer token for gated or private models.
    pub hf_token: Option<String>,
    /// Base URL for `HuggingFace` API and file resolution (`https://huggingface.co`).
    pub base_url: String,
    /// Optional GGUF quantization selector (e.g. `"Q4_K_M"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_quant: Option<String>,
}

impl HfRepoSpec {
    /// Construct a new [`HfRepoSpec`] for `repo_id` with default revision `"main"` and base URL `DEFAULT_HF_HUB_BASE_URL`.
    #[must_use]
    pub fn new(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: DEFAULT_HF_REVISION.to_owned(),
            hf_token: None,
            base_url: DEFAULT_HF_HUB_BASE_URL.to_owned(),
            requested_quant: None,
        }
    }

    /// Override the target revision (branch, tag, or commit SHA).
    #[must_use]
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    /// Configure a `HuggingFace` bearer token for gated or private repositories.
    #[must_use]
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.hf_token = Some(token.into());
        self
    }

    /// Configure an optional `HuggingFace` bearer token.
    #[must_use]
    pub fn with_optional_token(mut self, token: Option<String>) -> Self {
        self.hf_token = token;
        self
    }

    /// Override the `HuggingFace` Hub base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Request a specific GGUF quantization tag (e.g. `"Q4_K_M"`).
    #[must_use]
    pub fn with_quant(mut self, quant: impl Into<String>) -> Self {
        let q = quant.into();
        let trimmed = q.trim();
        self.requested_quant = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        self
    }

    /// Return the upstream `<org>/<repo>` path stripped of any `:QUANT` tag suffix.
    #[must_use]
    pub fn upstream_repo_id(&self) -> &str {
        split_repo_and_quant_suffix(&self.repo_id).0
    }

    /// Return the effective GGUF quantization tag from `requested_quant` or a `:QUANT` suffix on `repo_id`.
    #[must_use]
    pub fn effective_quant(&self) -> Option<&str> {
        self.requested_quant
            .as_deref()
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .or_else(|| split_repo_and_quant_suffix(&self.repo_id).1)
    }

    /// Return the sanitized OPFS directory prefix (`repo_id` with `/` and `:` mapped to `"__"`).
    #[must_use]
    pub fn sanitized_opfs_dir(&self) -> String {
        crate::verified_dir::sanitize_directory_prefix(&self.repo_id)
    }

    /// Return the `HuggingFace` API model info endpoint URL (`{base_url}/api/models/{repo_id}/revision/{revision}?blobs=true`).
    #[must_use]
    pub fn api_info_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        let repo = self.upstream_repo_id();
        format!(
            "{base}/api/models/{repo}/revision/{}?blobs=true",
            self.revision
        )
    }

    /// Return the `HuggingFace` resolve base URL (`{base_url}/{repo_id}/resolve/{revision}`).
    #[must_use]
    pub fn resolve_base_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        let repo = self.upstream_repo_id();
        format!("{base}/{repo}/resolve/{}", self.revision)
    }

    /// Return the flattened OPFS filename (`{sanitized_dir}__{rfilename}`).
    #[must_use]
    pub fn opfs_file_key(&self, rfilename: &str) -> String {
        let sanitized_file = rfilename
            .trim_start_matches('/')
            .replace('/', OPFS_PATH_SEPARATOR);
        format!(
            "{}{OPFS_PATH_SEPARATOR}{sanitized_file}",
            self.sanitized_opfs_dir()
        )
    }

    /// Return the OPFS verified manifest filename scoped to this repository.
    #[must_use]
    pub fn opfs_verified_manifest_key(&self) -> String {
        self.opfs_file_key(VerifiedManifest::FILE_NAME)
    }
}

/// `HuggingFace` Hub API model metadata response (`GET {base_url}/api/models/{repo_id}/revision/{revision}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfModelApiInfo {
    /// Canonical repository identifier (`<org>/<repo>`).
    pub id: String,
    /// Commit SHA for the resolved revision.
    #[serde(default)]
    pub sha: Option<String>,
    /// Repository file entries (`siblings[]`).
    #[serde(default)]
    pub siblings: Vec<HfSiblingEntry>,
}

/// Single file entry inside [`HfModelApiInfo::siblings`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfSiblingEntry {
    /// Relative filename within the repository.
    pub rfilename: String,
    /// Direct file size in bytes if reported at top level.
    #[serde(default)]
    pub size: Option<u64>,
    /// Git blob object ID if reported.
    #[serde(default, alias = "blobId")]
    pub blob_id: Option<String>,
    /// Git LFS pointer metadata containing 64-bit size and SHA-256 `oid`.
    #[serde(default)]
    pub lfs: Option<HfLfsInfo>,
}

/// Git LFS metadata attached to large files in [`HfSiblingEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfLfsInfo {
    /// Hex-encoded 64-character SHA-256 digest of the LFS payload.
    ///
    /// The tree API names it `oid`; the revision API (`?blobs=true`) names it `sha256`.
    #[serde(alias = "sha256")]
    pub oid: String,
    /// Authoritative 64-bit byte size of the LFS payload.
    pub size: u64,
    /// Size of the Git LFS pointer file in bytes.
    #[serde(default, alias = "pointerSize")]
    pub pointer_size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) struct CachedModelsRegistry {
    pub(crate) records: BTreeMap<String, CachedModelRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CachedModelRecord {
    pub(crate) repo_id: String,
    pub(crate) opfs_files: Vec<String>,
    pub(crate) total_bytes: u64,
}

/// Persistent OPFS sidecar metadata tracking in-flight `.part` downloads across drops and browser reloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpfsPartProgressMeta {
    /// Canonical repository ID (`<org>/<repo>`).
    pub repo_id: String,
    /// Relative file path within the repository.
    pub rfilename: String,
    /// Flattened OPFS file key for the final verified artefact.
    pub opfs_key: String,
    /// Bytes durably flushed to `<opfs_key>.part`.
    pub persisted_bytes: u64,
    /// Expected total byte size of the complete artefact.
    pub expected_total_bytes: u64,
    /// Expected hex digest (SHA-256 or Git blob SHA-1) if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<String>,
    /// Cached upstream `ETag` header used for `If-Range` resumption validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
}

/// Cooperative pause, resume, and abort flags for an in-flight download.
#[derive(Debug, Clone, Default)]
pub struct DownloadControlFlags {
    /// Signals immediate cancellation while preserving flushed OPFS `.part` bytes.
    pub abort_flag: Arc<AtomicBool>,
    /// Signals cooperative pause while preserving flushed OPFS `.part` bytes.
    pub pause_flag: Arc<AtomicBool>,
    /// When `true`, setting `pause_flag` immediately yields [`crate::WebError::DownloadPaused`]
    /// after flushing the current chunk to OPFS `.part` so the caller can resume later via HTTP `Range`.
    pub return_on_pause: Arc<AtomicBool>,
}

pub(crate) struct FileStreamContext<'a> {
    pub(crate) spec: &'a HfRepoSpec,
    pub(crate) rfilename: &'a str,
    pub(crate) opfs_key: &'a str,
    pub(crate) part_opfs_key: &'a str,
    pub(crate) file_url: &'a str,
    pub(crate) known_lfs: Option<(u64, String)>,
    pub(crate) expected_size: Option<u64>,
    pub(crate) handle: &'a OpfsSyncHandle,
    pub(crate) ingestor: &'a crate::storage::StreamingBundleIngestor,
    pub(crate) multiplexer: &'a OpfsHandleMultiplexer,
    pub(crate) download_manager: &'a DownloadManager,
    pub(crate) controls: &'a DownloadControlFlags,
}

/// Required Git blob SHA-1 hex digest character count (`L67.4.2`).
pub const GIT_BLOB_SHA1_HEX_LENGTH: usize = 40;

pub(crate) fn is_valid_sha256_hex(candidate: &str) -> bool {
    candidate.len() == SHA256_HEX_LENGTH && candidate.chars().all(|c| c.is_ascii_hexdigit())
}

pub(crate) fn is_valid_git_blob_sha1_hex(candidate: &str) -> bool {
    candidate.len() == GIT_BLOB_SHA1_HEX_LENGTH && candidate.chars().all(|c| c.is_ascii_hexdigit())
}

pub(crate) fn is_valid_artefact_digest_hex(candidate: &str) -> bool {
    is_valid_sha256_hex(candidate) || is_valid_git_blob_sha1_hex(candidate)
}

impl core::fmt::Debug for HfRepoSpec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let redacted_token = if self.hf_token.is_some() {
            Some("HubToken(***)")
        } else {
            None
        };
        f.debug_struct("HfRepoSpec")
            .field("repo_id", &self.repo_id)
            .field("revision", &self.revision)
            .field("hf_token", &redacted_token)
            .field("base_url", &self.base_url)
            .field("requested_quant", &self.requested_quant)
            .finish()
    }
}
