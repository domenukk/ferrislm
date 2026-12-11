//! `HuggingFace` Hub manifest resolution, model shard discovery, and path sanitization.

use std::collections::BTreeSet;

use crate::{Error, Result};

/// Canonical name of the model configuration file.
pub const FILE_CONFIG_JSON: &str = "config.json";
/// Canonical name of the fast tokenizer JSON file.
pub const FILE_TOKENIZER_JSON: &str = "tokenizer.json";
/// Canonical name of the tokenizer configuration file.
pub const FILE_TOKENIZER_CONFIG_JSON: &str = "tokenizer_config.json";
/// Canonical name of the generation configuration file.
pub const FILE_GENERATION_CONFIG_JSON: &str = "generation_config.json";
/// Canonical name of the Jinja chat template file.
pub const FILE_CHAT_TEMPLATE_JINJA: &str = "chat_template.jinja";
/// Canonical name of the sharded safetensors index file.
pub const FILE_SAFETENSORS_INDEX_JSON: &str = "model.safetensors.index.json";
/// File extension for `SafeTensors` weight shards.
pub const EXT_SAFETENSORS: &str = ".safetensors";

/// Substring for training optimizer checkpoint weights to exclude.
pub const EXCLUDED_OPTIMIZER_SUBSTR: &str = "optimizer";
/// Substring for training arguments to exclude.
pub const EXCLUDED_TRAINING_ARGS_SUBSTR: &str = "training_args";
/// Substring for learning rate scheduler states to exclude.
pub const EXCLUDED_SCHEDULER_SUBSTR: &str = "scheduler";
/// Substring for gradient scaler states to exclude.
pub const EXCLUDED_SCALER_SUBSTR: &str = "scaler";
/// Substring for random number generator states to exclude.
pub const EXCLUDED_RNG_STATE_SUBSTR: &str = "rng_state";
/// Path traversal substring forbidden in repository-relative paths.
pub const PATH_TRAVERSAL_SUBSTR: &str = "..";

/// Required character length of a SHA-256 hexadecimal digest string.
pub const SHA256_HEX_LENGTH: usize = 64;
/// Required character length of a Git blob SHA-1 hexadecimal digest string.
pub const GIT_BLOB_SHA1_HEX_LENGTH: usize = 40;

/// Returns `true` if `filename` is a required model inference artefact.
///
/// Matches `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`,
/// `chat_template.jinja`, `model.safetensors.index.json`, and any `*.safetensors` weight shard
/// (excluding training optimizer states or non-inference files).
#[must_use]
pub fn is_required_model_file(filename: &str) -> bool {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.contains(PATH_TRAVERSAL_SUBSTR) {
        return false;
    }

    let basename = trimmed.rsplit('/').next().unwrap_or(trimmed);
    if basename == FILE_CONFIG_JSON
        || basename == FILE_TOKENIZER_JSON
        || basename == FILE_TOKENIZER_CONFIG_JSON
        || basename == FILE_GENERATION_CONFIG_JSON
        || basename == FILE_CHAT_TEMPLATE_JINJA
        || basename == FILE_SAFETENSORS_INDEX_JSON
    {
        return true;
    }

    let lower = basename.to_ascii_lowercase();
    if lower.ends_with(EXT_SAFETENSORS) {
        if lower.contains(EXCLUDED_OPTIMIZER_SUBSTR)
            || lower.contains(EXCLUDED_TRAINING_ARGS_SUBSTR)
            || lower.contains(EXCLUDED_SCHEDULER_SUBSTR)
            || lower.contains(EXCLUDED_SCALER_SUBSTR)
            || lower.contains(EXCLUDED_RNG_STATE_SUBSTR)
        {
            return false;
        }
        return true;
    }

    false
}

/// Validates that a git revision segment contains no path traversal sequences or forbidden characters.
///
/// # Errors
/// Returns [`Error::Config`] if `rev` is empty or invalid.
pub fn validate_revision_segment(rev: &str) -> Result<()> {
    let trimmed = rev.trim();
    if trimmed.is_empty()
        || trimmed.contains(PATH_TRAVERSAL_SUBSTR)
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
    {
        return Err(Error::Config(format!(
            "Invalid git revision segment: '{rev}'"
        )));
    }
    Ok(())
}

/// Validates that a repository-relative file path contains no path traversal sequences or unsafe characters.
///
/// # Errors
/// Returns [`Error::Config`] if validation fails.
pub fn validate_relative_path(path: &str) -> Result<()> {
    if path.is_empty()
        || path.starts_with('/')
        || path.starts_with('\\')
        || path.contains('\\')
        || path.contains('\0')
        || path.contains(':')
    {
        return Err(Error::Config(format!(
            "Path traversal or unsafe character in relative path: '{path}'"
        )));
    }

    for component in path.split('/') {
        if component.is_empty() || component == "." || component == PATH_TRAVERSAL_SUBSTR {
            return Err(Error::Config(format!(
                "Path traversal component in relative path: '{path}'"
            )));
        }
    }
    Ok(())
}

/// Checks whether `s` is a valid 64-character lowercase/uppercase hexadecimal SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == SHA256_HEX_LENGTH && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Checks whether `s` is a valid 40-character lowercase/uppercase hexadecimal Git blob SHA-1 digest.
#[must_use]
pub fn is_valid_git_blob_sha1_hex(s: &str) -> bool {
    s.len() == GIT_BLOB_SHA1_HEX_LENGTH && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// Resolved digest extracted from Hugging Face tree or revision metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ResolvedDigest {
    /// SHA-256 hex digest (typically for Git LFS objects).
    Sha256(String),
    /// Git blob SHA-1 hex digest (for Git small files).
    GitBlobSha1(String),
}

impl ResolvedDigest {
    /// Returns the hex digest string slice.
    #[must_use]
    pub const fn hex(&self) -> &str {
        match self {
            Self::Sha256(h) | Self::GitBlobSha1(h) => h.as_str(),
        }
    }
}

/// Extract either an LFS SHA-256 digest or a Git blob SHA-1 digest from metadata strings.
#[must_use]
pub fn extract_digest(lfs_oid: Option<&str>, git_blob_id: Option<&str>) -> Option<ResolvedDigest> {
    if let Some(oid) = lfs_oid {
        let trimmed = oid.trim();
        if is_valid_sha256_hex(trimmed) {
            return Some(ResolvedDigest::Sha256(trimmed.to_ascii_lowercase()));
        }
    }
    if let Some(blob) = git_blob_id {
        let trimmed = blob.trim();
        if is_valid_sha256_hex(trimmed) {
            return Some(ResolvedDigest::Sha256(trimmed.to_ascii_lowercase()));
        }
        if is_valid_git_blob_sha1_hex(trimmed) {
            return Some(ResolvedDigest::GitBlobSha1(trimmed.to_ascii_lowercase()));
        }
    }
    None
}

#[derive(Debug, serde::Deserialize)]
struct RawIndexMap {
    #[serde(default)]
    weight_map: std::collections::BTreeMap<String, String>,
}

/// Parse and discover all unique shard filenames declared inside a `.safetensors.index.json` file.
///
/// # Errors
/// Returns [`Error::Config`] if the JSON is malformed, path traversal is detected, or no shards exist.
pub fn discover_shards_from_index(index_json: &[u8]) -> Result<BTreeSet<String>> {
    let raw: RawIndexMap = serde_json::from_slice(index_json)
        .map_err(|e| Error::Config(format!("Failed to parse safetensors index JSON: {e}")))?;

    let mut shards = BTreeSet::new();
    for shard_name in raw.weight_map.into_values() {
        validate_relative_path(&shard_name)?;
        shards.insert(shard_name);
    }
    if shards.is_empty() {
        return Err(Error::Config(
            "Safetensors index contains no shards in weight_map".to_owned(),
        ));
    }
    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_required_model_file() {
        assert!(is_required_model_file("config.json"));
        assert!(is_required_model_file("tokenizer.json"));
        assert!(is_required_model_file("tokenizer_config.json"));
        assert!(is_required_model_file("generation_config.json"));
        assert!(is_required_model_file("chat_template.jinja"));
        assert!(is_required_model_file("model.safetensors.index.json"));
        assert!(is_required_model_file("model-00001-of-00004.safetensors"));
        assert!(is_required_model_file("model.safetensors"));

        // Reject non-inference or unsafe
        assert!(!is_required_model_file("README.md"));
        assert!(!is_required_model_file("optimizer.safetensors"));
        assert!(!is_required_model_file("training_args.bin"));
        assert!(!is_required_model_file("../secret.safetensors"));
        assert!(!is_required_model_file("/root.safetensors"));
        assert!(!is_required_model_file("model.bin"));
    }

    #[test]
    fn test_validate_revision_segment() {
        assert!(validate_revision_segment("main").is_ok());
        assert!(validate_revision_segment("v1.0.0").is_ok());
        assert!(validate_revision_segment("a1b2c3d4e5f6").is_ok());
        assert!(validate_revision_segment("").is_err());
        assert!(validate_revision_segment("../evil").is_err());
        assert!(validate_revision_segment("/evil").is_err());
        assert!(validate_revision_segment("evil\\path").is_err());
    }

    #[test]
    fn test_validate_relative_path() {
        assert!(validate_relative_path("config.json").is_ok());
        assert!(validate_relative_path("sub/folder/file.safetensors").is_ok());
        assert!(validate_relative_path("").is_err());
        assert!(validate_relative_path("../outside").is_err());
        assert!(validate_relative_path("sub/../outside").is_err());
        assert!(validate_relative_path("/absolute").is_err());
        assert!(validate_relative_path("win\\path").is_err());
        assert!(validate_relative_path("c:file").is_err());
    }

    #[test]
    fn test_discover_shards_from_index() {
        let json = br#"{
            "metadata": {"total_size": 12345},
            "weight_map": {
                "layer1.weight": "model-00001-of-00002.safetensors",
                "layer2.weight": "model-00002-of-00002.safetensors",
                "layer3.weight": "model-00001-of-00002.safetensors"
            }
        }"#;
        let shards = discover_shards_from_index(json).unwrap();
        assert_eq!(shards.len(), 2);
        assert!(shards.contains("model-00001-of-00002.safetensors"));
        assert!(shards.contains("model-00002-of-00002.safetensors"));

        let empty_json = br#"{"weight_map": {}}"#;
        assert!(discover_shards_from_index(empty_json).is_err());

        let traversal_json = br#"{"weight_map": {"w": "../escape.safetensors"}}"#;
        assert!(discover_shards_from_index(traversal_json).is_err());
    }

    #[test]
    fn test_extract_digest() {
        let sha256 = "60387258c9d78e44dfe217695f4f078cbf973abc69b826a61ee44e442629041d";
        let sha1 = "f52a96c2aca37e21622a324be8c24b0f5f355f24";

        let d1 = extract_digest(Some(sha256), None).unwrap();
        assert_eq!(d1, ResolvedDigest::Sha256(sha256.to_owned()));

        let d2 = extract_digest(None, Some(sha1)).unwrap();
        assert_eq!(d2, ResolvedDigest::GitBlobSha1(sha1.to_owned()));

        let d3 = extract_digest(Some("invalid"), Some(sha1)).unwrap();
        assert_eq!(d3, ResolvedDigest::GitBlobSha1(sha1.to_owned()));

        let d4 = extract_digest(None, None);
        assert!(d4.is_none());
    }
}
