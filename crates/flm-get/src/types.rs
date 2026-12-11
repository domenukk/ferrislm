//! Strongly typed domain schemas for hub providers, repository identifiers, manifests, and progress events.
use std::fmt;

use serde::{Deserialize, Serialize};

pub mod manifest;
pub mod tree;

pub use manifest::{VerifiedFileRecord, VerifiedManifest};
pub use tree::{
    LfsPointer, RepoTreeEntry, RevisionApiResponse, TreeEntryType,
    parse_repo_tree_or_revision_json, validate_relative_path,
};

pub use crate::{
    alias::{resolve_dynamic_repo_id, resolve_short_alias},
    modality::ModelModalityCapabilities,
    progress_types::HubDownloadProgress,
    ranking::{
        OptimalRankBreakdown, OptimalRankContext, SORT_KEY_OPTIMAL, SORT_LABEL_OPTIMAL,
        parse_ram_budget_bytes, rank_hub_models_optimal, score_model_optimal,
    },
    search::{
        BUCKET_1B_TO_3B_MAX_PARAMS, BUCKET_3B_TO_5B_MAX_PARAMS, BUCKET_7B_TO_10B_MAX_PARAMS,
        BUCKET_7B_TO_10B_MIN_PARAMS, BUCKET_10B_TO_20B_MAX_PARAMS, BUCKET_SUB1B_MAX_PARAMS,
        DEFAULT_HUB_SEARCH_LIMIT, FlmCompatibilityVerdict, HubGatedAccess, HubModelSummary,
        HubRepoAccessMetadata, HubRepoFilePresence, HubSearchQuery, HubSortOrder, ModelSizeBucket,
        ModelSizeBucketDescriptor, PinnedModelCatalog, format_parameter_count,
        parse_hub_models_search_json,
    },
};
use crate::{
    constants::{
        DEFAULT_HF_BASE_URL, DEFAULT_MODELSCOPE_BASE_URL, DEFAULT_REVISION,
        OFFICIAL_HF_WWW_BASE_URL,
    },
    error::{HubError, Result},
};

/// Redacted authentication token for Hugging Face Hub (`L67.4.4`).
///
/// Prints `HubToken(***)` in `Debug` and `Display` implementations so secrets are
/// never leaked to logs, telemetry, or error messages.
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HubToken(String);

impl HubToken {
    /// Wrap a raw bearer token string.
    #[must_use]
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }

    /// Return the raw token string slice for constructing the HTTP `Authorization` header.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Format the `Authorization: Bearer <token>` header value.
    #[must_use]
    pub fn bearer_header_value(&self) -> String {
        format!("Bearer {}", self.0)
    }
}

impl fmt::Debug for HubToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HubToken(***)")
    }
}

impl fmt::Display for HubToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HubToken(***)")
    }
}

/// Cryptographic digest of a repository artefact (`L67.4.2`).
///
/// Every file in a repository carries either a 64-character hex SHA-256 (`lfs.oid` / `lfs.sha256`)
/// or a 40-character hex git blob SHA-1 (`oid` / `blobId` over `b"blob {len}\0" ++ content`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "algo", content = "hex", rename_all = "snake_case")]
pub enum ArtefactDigest {
    /// Git LFS pointer SHA-256 digest (64 hex characters).
    Sha256(String),
    /// Git blob SHA-1 digest over `b"blob {len}\0" ++ content` (40 hex characters).
    GitBlobSha1(String),
}

impl ArtefactDigest {
    /// Return the hex digest string slice regardless of algorithm.
    #[must_use]
    pub const fn as_hex(&self) -> &str {
        match self {
            Self::Sha256(h) | Self::GitBlobSha1(h) => h.as_str(),
        }
    }

    /// Return `true` if this is a 256-bit LFS SHA-256 digest.
    #[must_use]
    pub const fn is_sha256(&self) -> bool {
        matches!(self, Self::Sha256(_))
    }

    /// Validate that the hex string has the expected length and ASCII hex characters.
    ///
    /// # Errors
    /// Returns [`HubError::UndigestedArtefact`] if the hex string is empty or malformed.
    pub fn validate(&self, path: &str) -> Result<()> {
        match self {
            Self::Sha256(hex) => {
                if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(HubError::UndigestedArtefact {
                        path: path.to_owned(),
                    });
                }
            }
            Self::GitBlobSha1(hex) => {
                if hex.len() != 40 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(HubError::UndigestedArtefact {
                        path: path.to_owned(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Remote model repository hosting provider.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
pub enum HubProvider {
    /// Official Hugging Face Hub (`https://huggingface.co`).
    #[default]
    HuggingFace,
    /// `ModelScope` Hub (`https://modelscope.cn`).
    ModelScope,
    /// Self-hosted or custom HF-compatible mirror endpoint.
    Custom {
        /// Base HTTP/HTTPS URL without trailing slash.
        base_url: String,
    },
}

impl HubProvider {
    /// Resolves an optional endpoint override into a canonical [`HubProvider`], normalizing
    /// explicit official Hugging Face origins (`https://huggingface.co` and
    /// `https://www.huggingface.co`, with optional trailing `/`) to [`Self::HuggingFace`].
    #[must_use]
    pub fn from_endpoint_override(endpoint_override: Option<&str>) -> Self {
        match endpoint_override
            .map(|raw| raw.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
        {
            Some(trimmed)
                if trimmed.eq_ignore_ascii_case(DEFAULT_HF_BASE_URL)
                    || trimmed.eq_ignore_ascii_case(OFFICIAL_HF_WWW_BASE_URL) =>
            {
                Self::HuggingFace
            }
            Some(trimmed) => Self::Custom {
                base_url: trimmed.to_owned(),
            },
            None => Self::HuggingFace,
        }
    }

    /// Returns the base URL string for this provider.
    #[must_use]
    pub const fn base_url(&self) -> &str {
        match self {
            Self::HuggingFace => DEFAULT_HF_BASE_URL,
            Self::ModelScope => DEFAULT_MODELSCOPE_BASE_URL,
            Self::Custom { base_url } => base_url.as_str(),
        }
    }

    /// Constructs the API tree listing endpoint URL for a repository and revision (`?recursive=true`).
    #[must_use]
    pub fn api_tree_url(&self, repo: &RepoId, revision: &Revision) -> String {
        format!(
            "{}/api/models/{}/{}/tree/{}?recursive=true",
            self.base_url().trim_end_matches('/'),
            repo.owner(),
            repo.name(),
            revision.as_str()
        )
    }

    /// Constructs the API revision blobs metadata URL for a repository and revision (`?blobs=true`).
    #[must_use]
    pub fn api_revision_blobs_url(&self, repo: &RepoId, revision: &Revision) -> String {
        format!(
            "{}/api/models/{}/{}/revision/{}?blobs=true",
            self.base_url().trim_end_matches('/'),
            repo.owner(),
            repo.name(),
            revision.as_str()
        )
    }

    /// Constructs the single-model metadata API URL (`/api/models/{owner}/{name}?blobs=true`).
    #[must_use]
    pub fn api_model_info_url(&self, repo: &RepoId) -> String {
        format!(
            "{}/api/models/{}/{}?blobs=true",
            self.base_url().trim_end_matches('/'),
            repo.owner(),
            repo.name()
        )
    }

    /// Constructs the direct file resolve download URL for a repository file.
    #[must_use]
    pub fn resolve_file_url(&self, repo: &RepoId, revision: &Revision, file_path: &str) -> String {
        let cleaned_path = file_path.trim_start_matches('/');
        format!(
            "{}/{}/{}/resolve/{}/{}",
            self.base_url().trim_end_matches('/'),
            repo.owner(),
            repo.name(),
            revision.as_str(),
            cleaned_path
        )
    }
}

/// Validated repository identifier consisting of an owner (organization/user) and repository name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RepoId {
    owner: String,
    name: String,
}

impl RepoId {
    /// Creates and validates a new `RepoId`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidRepoId`] if `owner` or `name` is empty or contains path traversal characters.
    pub fn new(owner: impl Into<String>, name: impl Into<String>) -> Result<Self> {
        let owner = owner.into();
        let name = name.into();
        validate_repo_segment(&owner, "owner")?;
        validate_repo_segment(&name, "name")?;
        Ok(Self { owner, name })
    }

    /// Parses a `RepoId` from a `"owner/name"` string.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidRepoId`] if the string does not contain exactly one `/` separating valid segments.
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim().trim_matches('/');
        let Some((owner, name)) = trimmed.split_once('/') else {
            return Err(HubError::InvalidRepoId {
                input: input.to_owned(),
                reason: "expected format 'owner/repo'",
            });
        };
        if name.contains('/') {
            return Err(HubError::InvalidRepoId {
                input: input.to_owned(),
                reason: "repository name must not contain additional '/' segments",
            });
        }
        Self::new(owner, name)
    }

    /// Returns the repository owner / organization name.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Returns the repository name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the default local directory folder name for this repository.
    #[must_use]
    pub fn folder_name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for RepoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.owner)?;
        f.write_str("/")?;
        f.write_str(&self.name)
    }
}

fn validate_repo_segment(segment: &str, label: &'static str) -> Result<()> {
    if segment.is_empty() {
        return Err(HubError::InvalidRepoId {
            input: segment.to_owned(),
            reason: label,
        });
    }
    if segment == "."
        || segment == ".."
        || segment.contains("..")
        || segment.contains('/')
        || segment.contains('\\')
        || segment.contains('\0')
    {
        return Err(HubError::InvalidRepoId {
            input: segment.to_owned(),
            reason: "contains forbidden path characters or traversal sequences",
        });
    }
    Ok(())
}

/// Validated git revision (branch name, tag, or commit SHA).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Revision(String);

impl Revision {
    /// Creates and validates a new `Revision`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidRepoId`] if the revision string is empty or contains forbidden characters.
    pub fn new(rev: impl Into<String>) -> Result<Self> {
        let rev = rev.into();
        let trimmed = rev.trim();
        flm_common::hf_manifest::validate_revision_segment(trimmed).map_err(|_err| {
            HubError::InvalidRepoId {
                input: rev.clone(),
                reason: "invalid git revision identifier",
            }
        })?;
        Ok(Self(trimmed.to_owned()))
    }

    /// Returns the revision string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for Revision {
    fn default() -> Self {
        Self(DEFAULT_REVISION.to_owned())
    }
}

impl fmt::Display for Revision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Complete specification of a remote model repository source.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HubSource {
    /// Remote hub provider endpoint.
    pub provider: HubProvider,
    /// Repository owner and name.
    pub repo_id: RepoId,
    /// Target git revision (branch, tag, or commit).
    pub revision: Revision,
}

impl HubSource {
    /// Creates a new `HubSource`.
    #[must_use]
    pub const fn new(provider: HubProvider, repo_id: RepoId, revision: Revision) -> Self {
        Self {
            provider,
            repo_id,
            revision,
        }
    }

    /// # Errors
    /// Returns [`HubError`] if the input cannot be parsed into a valid provider, repo ID, and revision.
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(HubError::InvalidRepoId {
                input: String::new(),
                reason: "source string cannot be empty",
            });
        }
        // Check first-party short aliases and dynamically discovered Hugging Face models first
        if let Some(canonical_repo) = resolve_dynamic_repo_id(trimmed) {
            let repo_id = RepoId::parse(&canonical_repo)?;
            return Ok(Self::new(
                HubProvider::default(),
                repo_id,
                Revision::default(),
            ));
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Self::parse_url(trimmed);
        }
        if trimmed.starts_with("hf://") {
            let parsed = crate::uri::ModelSourceUri::parse(trimmed)?;
            if let Some(repo_id) = parsed.repo_id() {
                let revision = match parsed.revision() {
                    Some(r) => Revision::new(r)?,
                    None => Revision::default(),
                };
                return Ok(Self::new(HubProvider::default(), repo_id.clone(), revision));
            }
        }
        // Check for @revision or :revision suffix
        if let Some((repo_part, rev_part)) = trimmed.split_once('@') {
            let repo_id = RepoId::parse(repo_part)?;
            let revision = Revision::new(rev_part)?;
            return Ok(Self::new(HubProvider::default(), repo_id, revision));
        }
        let repo_id = RepoId::parse(trimmed)?;
        Ok(Self::new(
            HubProvider::default(),
            repo_id,
            Revision::default(),
        ))
    }

    fn parse_url(url: &str) -> Result<Self> {
        let uri: http::Uri = match url.parse() {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(url = %url, error = %err, "Failed parsing URL as HTTP URI");
                return Err(HubError::InvalidUrl {
                    url: url.to_owned(),
                    reason: "malformed HTTP/HTTPS URI",
                });
            }
        };
        let scheme = uri.scheme_str().ok_or_else(|| HubError::InvalidUrl {
            url: url.to_owned(),
            reason: "missing URI scheme",
        })?;
        if scheme != "http" && scheme != "https" {
            return Err(HubError::InvalidUrl {
                url: url.to_owned(),
                reason: "URI scheme must be http or https",
            });
        }
        let authority = uri.authority().ok_or_else(|| HubError::InvalidUrl {
            url: url.to_owned(),
            reason: "missing host authority",
        })?;
        let host = authority.host();
        let provider = if host.eq_ignore_ascii_case("huggingface.co")
            || host.eq_ignore_ascii_case("www.huggingface.co")
        {
            HubProvider::HuggingFace
        } else if host.eq_ignore_ascii_case("modelscope.cn")
            || host.eq_ignore_ascii_case("www.modelscope.cn")
        {
            HubProvider::ModelScope
        } else {
            HubProvider::Custom {
                base_url: format!("{scheme}://{authority}"),
            }
        };
        let path = uri.path().trim_matches('/');
        let segments: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        let (Some(&owner), Some(&name)) = (segments.first(), segments.get(1)) else {
            return Err(HubError::InvalidUrl {
                url: url.to_owned(),
                reason: "URL path must contain at least '/owner/repo'",
            });
        };
        let repo_id = RepoId::new(owner, name)?;
        // Check for /tree/<revision> or /resolve/<revision> or /blob/<revision>
        let revision = if let Some(&mode) = segments.get(2) {
            if mode == "tree" || mode == "resolve" || mode == "blob" {
                if let Some(&rev) = segments.get(3) {
                    Revision::new(rev)?
                } else {
                    Revision::default()
                }
            } else {
                Revision::default()
            }
        } else {
            Revision::default()
        };
        Ok(Self::new(provider, repo_id, revision))
    }

    /// Overrides the provider endpoint if an explicit base URL is supplied.
    #[must_use]
    pub fn with_endpoint_override(mut self, base_url: Option<&str>) -> Self {
        if let Some(url) = base_url {
            let trimmed = url.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                self.provider = HubProvider::from_endpoint_override(Some(trimmed));
            }
        }
        self
    }

    /// Overrides the target git revision if an explicit revision is supplied.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidRepoId`] if `revision` is invalid.
    pub fn with_revision_override(mut self, revision: Option<&str>) -> Result<Self> {
        if let Some(rev) = revision {
            self.revision = Revision::new(rev)?;
        }
        Ok(self)
    }

    /// Returns the modality capabilities (`vision`, `audio`, `thinking`, `tools`) for this repository.
    #[must_use]
    pub fn modality_capabilities(&self) -> ModelModalityCapabilities {
        let repo_str = self.repo_id.to_string();
        if let Some(cached) = PinnedModelCatalog::find_cached_model(&repo_str) {
            return cached.modalities;
        }
        ModelModalityCapabilities::from_metadata(&repo_str, self.repo_id.name())
    }
}

impl ModelSizeBucket {
    /// Maps this [`ModelSizeBucket`] to its canonical [`flm_config::ModelTierSlot`] (`L170.A.3`).
    #[must_use]
    pub const fn to_tier_slot(self) -> flm_config::ModelTierSlot {
        match self {
            Self::Sub1B => flm_config::ModelTierSlot::Tiny,
            Self::B1To3 | Self::B3To5 => flm_config::ModelTierSlot::Small,
            Self::B7To10 => flm_config::ModelTierSlot::Medium,
            Self::B10To20 => flm_config::ModelTierSlot::Large,
            Self::Over20B | Self::All | Self::Custom { .. } => flm_config::ModelTierSlot::XLarge,
        }
    }

    /// Resolves the canonical [`ModelSizeBucket`] for a local model from its probed metadata,
    /// identifier, and on-disk footprint (`L170.A.3`).
    #[must_use]
    pub fn resolve_for_local_model(
        id: &str,
        disk_bytes: u64,
        probed_weight_bytes: u64,
        total_params: Option<u64>,
    ) -> Self {
        if let Some(params) = total_params.filter(|&p| p > 0) {
            return Self::from_param_count(params);
        }
        if disk_bytes >= flm_common::constants::MIB {
            return Self::from_weight_bytes(disk_bytes);
        }
        if probed_weight_bytes >= flm_common::constants::MIB {
            return Self::from_weight_bytes(probed_weight_bytes);
        }
        if let Some(params) = crate::search_wire::parse_param_token_from_text(id) {
            return Self::from_param_count(params);
        }
        if disk_bytes > 0 {
            return Self::from_weight_bytes(disk_bytes);
        }
        Self::B3To5
    }
}

impl From<ModelSizeBucket> for flm_config::ModelTierSlot {
    fn from(bucket: ModelSizeBucket) -> Self {
        bucket.to_tier_slot()
    }
}

/// Options governing repository model pulls, including GGUF quantization selection, local folder
/// naming, and per-phone selective safetensors layer-range shard filtering.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullOptions {
    /// Optional GGUF quantization tag selector (e.g. `"Q4_K_M"`, `"UD-Q4_K_XL"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_quant: Option<String>,
    /// Optional local folder name override inside `models_dir`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder_override: Option<String>,
    /// Optional selective safetensors layer-range shard filter (`None` downloads all shards).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_filter: Option<crate::shard_filter::ShardLayerFilter>,
}

impl PullOptions {
    /// Construct default pull options downloading the full model (`shard_filter: None`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the requested GGUF quantization tag.
    #[must_use]
    pub fn with_quant(mut self, quant: impl Into<String>) -> Self {
        self.requested_quant = Some(quant.into());
        self
    }

    /// Set an explicit local destination folder override inside `models_dir`.
    #[must_use]
    pub fn with_folder_override(mut self, folder: impl Into<String>) -> Self {
        self.folder_override = Some(folder.into());
        self
    }

    /// Restrict sharded safetensors pulls to companion files plus shards matching `filter`.
    #[must_use]
    pub const fn with_shard_filter(
        mut self,
        filter: crate::shard_filter::ShardLayerFilter,
    ) -> Self {
        self.shard_filter = Some(filter);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_dynamic_discovered_model_short_name() -> Result<()> {
        let search_json = br#"[{
            "id": "mlx-community/Qwen3.5-14B-MLX-4bit",
            "author": "mlx-community",
            "downloads": 1200,
            "likes": 45,
            "trendingScore": 12.0,
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "4-bit"],
            "safetensors": {"total": 14000000000, "parameters": {"U32": 13000000000, "BF16": 1000000000}}
        }]"#;
        drop(parse_hub_models_search_json(
            search_json,
            &HubSearchQuery::default(),
        )?);
        let src = HubSource::parse("qwen3.5-14b")?;
        assert_eq!(src.repo_id.owner(), "mlx-community");
        assert_eq!(src.repo_id.name(), "Qwen3.5-14B-MLX-4bit");
        assert!(!src.modality_capabilities().is_multimodal());

        let aliased = HubSource::parse("qwen3.5-9b")?;
        assert_eq!(aliased.repo_id.owner(), "lmstudio-community");
        assert_eq!(aliased.repo_id.name(), "Qwen3.5-9B-MLX-4bit");
        Ok(())
    }

    #[test]
    fn test_modality_capabilities_35b_vs_8b() -> Result<()> {
        let src_8b = HubSource::parse("edge0-8b")?;
        assert!(!src_8b.modality_capabilities().supports_vision);
        assert!(!src_8b.modality_capabilities().supports_audio);

        let src_35b = HubSource::parse("edge0-35b")?;
        assert!(src_35b.modality_capabilities().supports_vision);
        assert!(src_35b.modality_capabilities().supports_audio);
        assert!(src_35b.modality_capabilities().is_multimodal());
        Ok(())
    }

    #[test]
    fn test_modality_from_config_json_vision_only_vs_omni() {
        let vision_only_cfg = r#"{"architectures": ["Qwen2_5_VLForConditionalGeneration"], "vision_config": {"hidden_size": 1280}}"#;
        let caps = ModelModalityCapabilities::from_config_json(
            vision_only_cfg,
            "custom-org/my-custom-model",
            "Custom fine-tuned checkpoint",
        );
        assert!(caps.supports_vision);
        assert!(!caps.supports_audio);

        let omni_cfg = r#"{"architectures": ["Qwen2_5OmniForConditionalGeneration"], "vision_config": {}, "audio_config": {"num_mel_bins": 128}}"#;
        let omni_caps = ModelModalityCapabilities::from_config_json(
            omni_cfg,
            "custom-org/my-omni-model",
            "Custom checkpoint",
        );
        assert!(omni_caps.supports_vision);
        assert!(omni_caps.supports_audio);
    }

    #[test]
    fn test_non_lfs_artefacts_are_verified_not_dropped() -> Result<()> {
        let tree_json = br#"[
            {"type": "file", "oid": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3", "size": 142, "path": "config.json"},
            {"type": "file", "oid": "0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33", "size": 512, "path": "tokenizer.json"},
            {"type": "file", "oid": "1111111111111111111111111111111111111111", "size": 4096, "path": "model.safetensors", "lfs": {"oid": "0101010101010101010101010101010101010101010101010101010101010101", "size": 4096}}
        ]"#;
        let entries = parse_repo_tree_or_revision_json(tree_json, "tree_api")?;
        assert_eq!(
            entries.len(),
            3,
            "config.json and tokenizer.json must never be dropped"
        );
        assert_eq!(
            entries[0].artefact_digest()?,
            ArtefactDigest::GitBlobSha1("a94a8fe5ccb19ba61c4c0873d391e987982fbbd3".to_owned())
        );
        assert_eq!(
            entries[1].artefact_digest()?,
            ArtefactDigest::Sha256("01".repeat(32))
        );
        assert_eq!(
            entries[2].artefact_digest()?,
            ArtefactDigest::GitBlobSha1("0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33".to_owned())
        );

        let missing_digest_json =
            br#"[{"type": "file", "oid": "", "size": 10, "path": "config.json"}]"#;
        let err = parse_repo_tree_or_revision_json(missing_digest_json, "tree_api")
            .expect_err("entry with neither digest must return UndigestedArtefact");
        assert!(matches!(err, HubError::UndigestedArtefact { path } if path == "config.json"));
        Ok(())
    }

    #[test]
    fn test_verified_manifest_schema_mismatch_fails_loudly() {
        let legacy_no_version = r#"{"files": {"config.json": {"size": 10, "sha256": null}}}"#;
        let err1 = VerifiedManifest::from_json_str(legacy_no_version)
            .expect_err("missing schema_version must fail loudly");
        assert!(matches!(
            err1,
            HubError::VerifiedManifestSchema {
                found: 0,
                expected: 1
            }
        ));

        let future_version = r#"{"schema_version": 99, "files": {}}"#;
        let err2 = VerifiedManifest::from_json_str(future_version)
            .expect_err("mismatched schema_version must fail loudly");
        assert!(matches!(
            err2,
            HubError::VerifiedManifestSchema {
                found: 99,
                expected: 1
            }
        ));

        let incompatible_artefacts_layout = r#"{"schema_version": 1, "artefacts": []}"#;
        let err3 = VerifiedManifest::from_json_str(incompatible_artefacts_layout)
            .expect_err("incompatible schema missing files map must fail loudly");
        assert!(matches!(
            err3,
            HubError::VerifiedManifestSchema {
                found: 0,
                expected: 1
            }
        ));
    }

    #[test]
    fn test_hub_token_debug_is_redacted() {
        let tok = HubToken::new("hf_super_secret_token_12345");
        let debug_repr = format!("{tok:?}");
        assert_eq!(debug_repr, "HubToken(***)");
        assert_eq!(format!("{tok}"), "HubToken(***)");
        assert!(!debug_repr.contains("hf_super_secret"));
    }

    #[test]
    fn test_parse_repo_tree_filters_redundant_onnx_and_bin_when_safetensors_present() -> Result<()>
    {
        let tree_json = br#"[
            {"type": "file", "oid": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3", "size": 1024, "path": "config.json"},
            {"type": "file", "oid": "0beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33", "size": 270000000, "path": "model.safetensors"},
            {"type": "file", "oid": "1beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33", "size": 270000000, "path": "pytorch_model.bin"},
            {"type": "file", "oid": "2beec7b5ea3f0fdbc95d0dd47f3c5bc275da8a33", "size": 540000000, "path": "onnx/model.onnx"}
        ]"#;
        let entries = parse_repo_tree_or_revision_json(tree_json, "tree_api")?;
        let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(paths, vec!["config.json", "model.safetensors"]);
        Ok(())
    }

    #[test]
    fn test_hub_provider_from_endpoint_override_normalizes_official_hf() {
        for official in [
            None,
            Some(""),
            Some("   "),
            Some("https://huggingface.co"),
            Some("https://huggingface.co/"),
            Some("https://www.huggingface.co"),
            Some("https://www.huggingface.co/"),
            Some("HTTPS://WWW.HUGGINGFACE.CO///"),
        ] {
            assert_eq!(
                HubProvider::from_endpoint_override(official),
                HubProvider::HuggingFace,
                "expected official HF endpoint {official:?} to normalize to HubProvider::HuggingFace"
            );
        }

        for custom in [
            "https://hf-mirror.corp.internal/",
            "https://huggingface.co:8443",
            "http://huggingface.co",
            "http://127.0.0.1:8080/",
        ] {
            let expected = custom.trim_end_matches('/').to_owned();
            assert_eq!(
                HubProvider::from_endpoint_override(Some(custom)),
                HubProvider::Custom { base_url: expected },
                "non-official endpoint {custom} must remain HubProvider::Custom"
            );
        }

        let www_cfg = crate::config::HubClientConfig::default()
            .with_hub_token(Some(HubToken::new("hf_www_test_secret")))
            .with_endpoint("https://www.huggingface.co/")
            .expect("valid www HF endpoint");
        assert!(
            www_cfg
                .hub_token_for_url("https://huggingface.co/api/models?sort=trendingScore")
                .is_some(),
            "explicit www.huggingface.co endpoint must still authorize token for normalized huggingface.co"
        );
    }
}
