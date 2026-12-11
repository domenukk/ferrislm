//! Strongly-typed model manifest and quota arithmetic.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, WebError};

/// Single model artefact (checkpoint chunk or shard) registered in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtefact {
    /// Relative path to the artefact file within the storage hierarchy.
    pub relative_path: String,
    /// Byte length of the artefact.
    pub size_bytes: u64,
    /// Expected SHA-256 hexadecimal checksum.
    pub sha256: String,
}

/// Unified verified manifest sidecar type defined in `flm-get` (`L67.4.6`).
pub use flm_get::types::{VerifiedFileRecord, VerifiedManifest};

/// Convenience extensions on [`VerifiedManifest`] for working with [`ModelArtefact`].
pub trait VerifiedManifestExt {
    /// Return all verified records mapped to [`ModelArtefact`] instances.
    #[must_use]
    fn artefacts(&self) -> Vec<ModelArtefact>;

    /// Check whether `artefact` matches a verified record in this manifest.
    #[must_use]
    fn is_artefact_verified(&self, artefact: &ModelArtefact) -> bool;

    /// Add or update a verified artefact in this manifest.
    fn add_verified(&mut self, artefact: ModelArtefact);
}

impl VerifiedManifestExt for VerifiedManifest {
    fn artefacts(&self) -> Vec<ModelArtefact> {
        self.files
            .iter()
            .map(|(path, rec)| {
                let sha = match rec.digest.as_ref() {
                    Some(d) => d.as_hex().to_owned(),
                    None => match &rec.sha256 {
                        Some(s) => s.clone(),
                        None => String::new(),
                    },
                };
                ModelArtefact::new(path, rec.size, sha)
            })
            .collect()
    }

    fn is_artefact_verified(&self, artefact: &ModelArtefact) -> bool {
        self.is_file_verified(
            &artefact.relative_path,
            artefact.size_bytes,
            &artefact.sha256,
        )
    }

    fn add_verified(&mut self, artefact: ModelArtefact) {
        self.insert(
            artefact.relative_path,
            artefact.size_bytes,
            Some(artefact.sha256),
        );
    }
}

impl ModelArtefact {
    /// Construct a new model artefact descriptor.
    #[must_use]
    pub fn new(
        relative_path: impl Into<String>,
        size_bytes: u64,
        sha256: impl Into<String>,
    ) -> Self {
        Self {
            relative_path: relative_path.into(),
            size_bytes,
            sha256: sha256.into(),
        }
    }

    /// Validate the artefact fields for integrity and safety.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if the relative path is empty, contains path traversal,
    /// or if the SHA-256 digest is malformed.
    pub fn validate(&self) -> Result<()> {
        if self.relative_path.is_empty() {
            return Err(WebError::Manifest(
                "Artefact relative_path cannot be empty".to_owned(),
            ));
        }
        if self.relative_path.starts_with('/') || self.relative_path.contains("..") {
            return Err(WebError::Manifest(format!(
                "Artefact relative_path '{}' must be relative without traversal ('..')",
                self.relative_path
            )));
        }
        if self.size_bytes == 0 {
            return Err(WebError::Manifest(format!(
                "Artefact '{}' size_bytes must be greater than zero",
                self.relative_path
            )));
        }
        let len = self.sha256.len();
        if (len != 64 && len != 40) || !self.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(WebError::Manifest(format!(
                "Artefact '{}' has invalid digest '{}': must be 64 (SHA-256) or 40 (GitBlobSha1) hex characters",
                self.relative_path, self.sha256
            )));
        }
        Ok(())
    }

    /// Verify that a downloaded byte payload is non-empty, matches `size_bytes`, and matches `sha256`.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if the payload is empty or size-mismatched, or
    /// [`WebError::DigestMismatch`] if the SHA-256 digest does not match.
    pub fn verify_payload(&self, payload: &[u8]) -> Result<()> {
        if payload.is_empty() {
            return Err(WebError::Manifest(format!(
                "Empty payload rejected for artefact '{}'",
                self.relative_path
            )));
        }
        let actual_size = u64::try_from(payload.len()).map_err(|err| {
            WebError::Manifest(format!("Payload length conversion failed: {err}"))
        })?;
        if actual_size != self.size_bytes {
            return Err(WebError::Manifest(format!(
                "Artefact '{}' size mismatch: expected {} bytes, got {actual_size} bytes",
                self.relative_path, self.size_bytes
            )));
        }
        let actual_hex = if self.sha256.len() == 40 {
            flm_get::verify::compute_git_blob_sha1_hex(payload)
        } else {
            let mut hasher = Sha256::new();
            hasher.update(payload);
            hex::encode(hasher.finalize())
        };
        if !actual_hex.eq_ignore_ascii_case(&self.sha256) {
            return Err(WebError::DigestMismatch {
                expected: self.sha256.clone(),
                actual: actual_hex,
            });
        }
        Ok(())
    }

    /// Resolve the full download URL against a configured base URL.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if `base_url` is empty or lacks a valid URL prefix.
    pub fn resolve_url(&self, base_url: &str) -> Result<String> {
        let trimmed_base = base_url.trim();
        if trimmed_base.is_empty() {
            return Err(WebError::Manifest("Base URL cannot be empty".to_owned()));
        }
        if !trimmed_base.starts_with("http://")
            && !trimmed_base.starts_with("https://")
            && !trimmed_base.starts_with('/')
        {
            return Err(WebError::Manifest(format!(
                "Base URL '{trimmed_base}' must have http://, https://, or absolute path prefix"
            )));
        }
        let base = trimmed_base.trim_end_matches('/');
        let path = self.relative_path.trim_start_matches('/');
        Ok(format!("{base}/{path}"))
    }
}

/// Default filename for model manifests.
pub const DEFAULT_MANIFEST_FILENAME: &str = "manifest.json";

/// Default 8B model identifier for browser target.
pub const DEFAULT_8B_MODEL_ID: &str = "edge0-8b-web";

/// Default quantization scheme tag.
pub const DEFAULT_8B_QUANT_SCHEME: &str = "q4_k_s";

/// Total declared bytes for the canonical 8B model checkpoint (4,635,678,720 B).
pub const DEFAULT_8B_TOTAL_BYTES: u64 = 4_635_678_720;

/// Default tiny model identifier for testing.
pub const DEFAULT_TINY_MODEL_ID: &str = "flm-tiny-model";

/// Default tiny model quantization scheme tag.
pub const DEFAULT_TINY_QUANT_SCHEME: &str = "q4_k_s";

/// Resolve a full manifest URL from a base URL or direct JSON URL.
#[must_use]
pub fn resolve_manifest_url(base_or_manifest_url: &str) -> String {
    let trimmed = base_or_manifest_url.trim();
    if std::path::Path::new(trimmed)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        trimmed.to_owned()
    } else {
        let base = trimmed.trim_end_matches('/');
        format!("{base}/{DEFAULT_MANIFEST_FILENAME}")
    }
}

/// Strongly-typed model manifest served alongside the application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    /// Model identifier (e.g. `edge0-8b-web`).
    #[serde(alias = "name")]
    pub model_id: String,
    /// Quantization scheme tag (e.g. `q4_k_s`).
    #[serde(alias = "quant")]
    pub quant_scheme: String,
    /// Total byte size across all artefacts.
    pub total_bytes: u64,
    /// List of artefacts comprising the model.
    #[serde(alias = "artifacts")]
    pub artefacts: Vec<ModelArtefact>,
}

impl ModelManifest {
    /// Construct a new manifest, calculating total bytes as the sum of artefact sizes.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        quant_scheme: impl Into<String>,
        artefacts: Vec<ModelArtefact>,
    ) -> Self {
        let total_bytes = artefacts.iter().map(|a| a.size_bytes).sum();
        Self {
            model_id: model_id.into(),
            quant_scheme: quant_scheme.into(),
            total_bytes,
            artefacts,
        }
    }

    /// Construct a new manifest with explicit total byte count.
    #[must_use]
    pub fn with_explicit_total(
        model_id: impl Into<String>,
        quant_scheme: impl Into<String>,
        total_bytes: u64,
        artefacts: Vec<ModelArtefact>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            quant_scheme: quant_scheme.into(),
            total_bytes,
            artefacts,
        }
    }

    /// Parse and validate a manifest from a JSON string.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if parsing fails or manifest validation fails.
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let manifest: Self = serde_json::from_str(json_str).map_err(|err| {
            WebError::Manifest(format!("Failed to parse model manifest JSON: {err}"))
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Construct a manifest from a list of Hugging Face repository tree entries.
    /// Errors
    /// Returns `WebError::Manifest` if no artifacts are found.
    /// # Errors
    /// Returns `WebError::Manifest` if no artifacts are found.
    pub fn from_hub_entries(
        model_id: impl Into<String>,
        entries: &[flm_get::types::RepoTreeEntry],
    ) -> Result<Self> {
        let mut artefacts = Vec::new();
        for entry in entries {
            if entry.entry_type == flm_get::types::TreeEntryType::File {
                let digest = entry.artefact_digest()?;
                let size_bytes = entry.effective_size();
                artefacts.push(ModelArtefact::new(
                    entry.path.clone(),
                    size_bytes,
                    digest.as_hex(),
                ));
            }
        }
        if artefacts.is_empty() {
            return Err(WebError::Manifest(
                "No verifiable artefacts found in repository tree".to_owned(),
            ));
        }
        let m = Self::new(model_id, "hub", artefacts);
        m.validate()?;
        Ok(m)
    }

    /// Serialize the manifest to a pretty-printed JSON string.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if serialization fails.
    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|err| WebError::Manifest(format!("Failed to serialize model manifest: {err}")))
    }

    /// Validate internal structural consistency and artefact sanity.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if model ID is empty, artefacts are empty,
    /// sum of artefact sizes does not equal `total_bytes`, or any artefact is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.model_id.trim().is_empty() {
            return Err(WebError::Manifest("Model ID cannot be empty".to_owned()));
        }
        if self.quant_scheme.trim().is_empty() {
            return Err(WebError::Manifest(
                "Quantization scheme cannot be empty".to_owned(),
            ));
        }
        if self.artefacts.is_empty() {
            return Err(WebError::Manifest(
                "Manifest must contain at least one artefact".to_owned(),
            ));
        }

        let mut calculated_total = 0u64;
        for artefact in &self.artefacts {
            artefact.validate()?;
            calculated_total = calculated_total
                .checked_add(artefact.size_bytes)
                .ok_or_else(|| {
                    WebError::Manifest("Total artefact size calculation overflowed".to_owned())
                })?;
        }

        if calculated_total != self.total_bytes {
            return Err(WebError::Manifest(format!(
                "Declared total_bytes ({}) does not match sum of artefact sizes ({calculated_total})",
                self.total_bytes
            )));
        }

        Ok(())
    }

    /// Find an artefact matching the given relative path.
    #[must_use]
    pub fn find_artefact(&self, relative_path: &str) -> Option<&ModelArtefact> {
        self.artefacts
            .iter()
            .find(|a| a.relative_path == relative_path)
    }

    /// Resolve download URL for the artefact at `index`.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if index is out of bounds or URL resolution fails.
    pub fn resolve_artefact_url(&self, base_url: &str, index: usize) -> Result<String> {
        let artefact = self.artefacts.get(index).ok_or_else(|| {
            WebError::Manifest(format!(
                "Artefact index {index} out of bounds (len: {})",
                self.artefacts.len()
            ))
        })?;
        artefact.resolve_url(base_url)
    }

    /// Calculate the remaining missing bytes needed across all artefacts.
    ///
    /// Re-probing after a completed download requires only missing bytes.
    #[must_use]
    pub fn missing_bytes(&self, check_existing_size: impl Fn(&str) -> Option<u64>) -> u64 {
        let mut missing = 0u64;
        for artefact in &self.artefacts {
            match check_existing_size(&artefact.relative_path) {
                Some(existing_size) if existing_size == artefact.size_bytes => {
                    // Fully and correctly downloaded — 0 additional bytes needed
                }
                Some(existing_size) if existing_size < artefact.size_bytes => {
                    // Partial download on disk — only remaining bytes needed
                    missing =
                        missing.saturating_add(artefact.size_bytes.saturating_sub(existing_size));
                }
                _ => {
                    // Missing or invalid size — entire file needed
                    missing = missing.saturating_add(artefact.size_bytes);
                }
            }
        }
        missing
    }

    /// Returns `true` if all artefacts exist with exact matching byte sizes.
    #[must_use]
    pub fn is_cached_complete(&self, check_existing_size: impl Fn(&str) -> Option<u64>) -> bool {
        self.missing_bytes(check_existing_size) == 0
    }

    /// Verify that available quota headroom is sufficient for the missing checkpoint bytes.
    ///
    /// # Errors
    /// Returns [`WebError::QuotaExceeded`] if `available_bytes < missing_bytes`.
    pub fn required_quota_headroom(
        &self,
        available_bytes: u64,
        check_existing_size: impl Fn(&str) -> Option<u64>,
    ) -> Result<u64> {
        let missing = self.missing_bytes(check_existing_size);
        if available_bytes < missing {
            return Err(WebError::QuotaExceeded {
                required_bytes: missing,
                available_bytes,
            });
        }
        Ok(missing)
    }

    /// Fetch and parse a model manifest from a remote URL.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if the HTTP request fails or if manifest parsing/validation fails.
    #[cfg(target_arch = "wasm32")]
    // NOLINT: wasm32 single-threaded executor
    #[expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )]
    pub async fn fetch_remote(url: &str) -> Result<Self> {
        use wasm_bindgen::JsCast;

        let init = web_sys::RequestInit::new();
        init.set_method("GET");
        let headers = web_sys::Headers::new()
            .map_err(|e| WebError::Manifest(format!("Failed to create headers: {e:?}")))?;
        headers
            .set("Accept", "application/json")
            .map_err(|e| WebError::Manifest(format!("Failed to set Accept header: {e:?}")))?;
        init.set_headers(&headers);

        let promise = crate::download::global_fetch(url, &init)?;
        let resp_val = wasm_bindgen_futures::JsFuture::from(promise)
            .await
            .map_err(|e| {
                WebError::Manifest(format!("Fetch manifest request failed for {url}: {e:?}"))
            })?;

        let response: web_sys::Response = resp_val
            .dyn_into()
            .map_err(|e| WebError::Manifest(format!("Expected Response object: {e:?}")))?;

        let status = response.status();
        if status == 401 || status == 403 {
            return Err(WebError::AuthRequired {
                repo: url.to_owned(),
            });
        }
        if status != 200 {
            return Err(WebError::Manifest(format!(
                "HTTP request for manifest at {url} returned status {status}"
            )));
        }

        let text_promise = response
            .text()
            .map_err(|e| WebError::Manifest(format!("Failed to read manifest text: {e:?}")))?;
        let text_val = wasm_bindgen_futures::JsFuture::from(text_promise)
            .await
            .map_err(|e| {
                WebError::Manifest(format!("Failed to resolve manifest text promise: {e:?}"))
            })?;

        let json_text = text_val.as_string().ok_or_else(|| {
            WebError::Manifest("Manifest response text was not a string".to_owned())
        })?;

        Self::from_json_str(&json_text)
    }

    /// Fetch and parse a model manifest from a remote URL or local path on non-wasm targets.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] on parse or read failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn fetch_remote(url: &str) -> Result<Self> {
        core::future::ready(()).await;
        match Self::from_json_str(url) {
            Ok(manifest) => Ok(manifest),
            Err(parse_err) => {
                let path = std::path::Path::new(url);
                if path.exists() {
                    match std::fs::read_to_string(path) {
                        Ok(content) => match Self::from_json_str(&content) {
                            Ok(manifest) => Ok(manifest),
                            Err(content_err) => Err(WebError::Manifest(format!(
                                "Failed to parse manifest JSON at {url}: {content_err}"
                            ))),
                        },
                        Err(io_err) => Err(WebError::Manifest(format!(
                            "Failed to read manifest file at {url}: {io_err}"
                        ))),
                    }
                } else {
                    Err(WebError::Manifest(format!(
                        "Remote HTTP manifest fetching is supported on wasm32 targets (requested: {url}, inline parse error: {parse_err})"
                    )))
                }
            }
        }
    }

    /// Verify that a downloaded payload for `relative_path` matches the manifest size and SHA-256 checksum.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if the artefact path is missing or payload size is invalid,
    /// or [`WebError::DigestMismatch`] if the SHA-256 digest does not match.
    pub fn verify_artefact_payload(&self, relative_path: &str, payload: &[u8]) -> Result<()> {
        let artefact = self.find_artefact(relative_path).ok_or_else(|| {
            WebError::Manifest(format!("Artefact '{relative_path}' not found in manifest"))
        })?;
        artefact.verify_payload(payload)
    }

    /// Resolve a model manifest from an explicit remote URL / inline JSON string or fetch the served `"manifest.json"`.
    ///
    /// Requires a valid manifest JSON or remote URL; never falls back to fabricated placeholder digests.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if fetching or parsing fails.
    #[cfg(target_arch = "wasm32")]
    // NOLINT: wasm32 single-threaded executor
    #[expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )]
    pub async fn remote_or_default(remote_url: Option<&str>) -> Result<Self> {
        if let Some(raw_url) = remote_url {
            let trimmed = raw_url.trim();
            if !trimmed.is_empty() {
                if trimmed.starts_with('{') {
                    return Self::from_json_str(trimmed);
                }
                let manifest_url = resolve_manifest_url(trimmed);
                return Self::fetch_remote(&manifest_url).await;
            }
        }

        match Self::fetch_remote(DEFAULT_MANIFEST_FILENAME).await {
            Ok(manifest) => Ok(manifest),
            Err(err) => {
                tracing::debug!("Default manifest fetch skipped ({err}); no fallback available");
                Err(err)
            }
        }
    }

    /// Resolve a model manifest from an explicit remote URL / inline JSON string on non-wasm targets.
    ///
    /// Requires a valid manifest JSON or file path; never falls back to fabricated placeholder digests.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] on failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn remote_or_default(remote_url: Option<&str>) -> Result<Self> {
        if let Some(raw_url) = remote_url {
            let trimmed = raw_url.trim();
            if !trimmed.is_empty() {
                if trimmed.starts_with('{') {
                    return Self::from_json_str(trimmed);
                }
                let manifest_url = resolve_manifest_url(trimmed);
                return Self::fetch_remote(&manifest_url).await;
            }
        }
        Err(WebError::Manifest(
            "No remote URL provided and fallback is disabled".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_validation_rejects_empty_and_trivial_payloads() {
        // 1. Zero-byte artefact is rejected by validate
        let empty_artefact = ModelArtefact::new(
            "weights.safetensors",
            0,
            // FIXTURE-DIGEST: test vector for empty-payload rejection
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        );
        assert!(empty_artefact.validate().is_err());

        // 2. Empty artefacts list in ModelManifest is rejected by validate
        let empty_manifest = ModelManifest::new("edge0-8b-web", "q4_k_s", vec![]);
        assert!(empty_manifest.validate().is_err());

        // 3. A valid non-empty artefact rejects empty payload b"" and trivial payloads b"a" / b"Hello"
        let real_payload = b"safetensors_real_header_and_weight_bytes";
        let real_sha256 = {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(real_payload);
            hex::encode(hasher.finalize())
        };
        let payload_len_u64 =
            u64::try_from(real_payload.len()).expect("payload length fits in u64");
        let artefact = ModelArtefact::new("model.safetensors", payload_len_u64, &real_sha256);
        assert!(artefact.validate().is_ok());

        // Rejects empty payload b""
        assert!(artefact.verify_payload(b"").is_err());
        // Rejects trivial 1-byte payload b"a"
        assert!(artefact.verify_payload(b"a").is_err());
        // Rejects trivial 5-byte payload b"Hello"
        assert!(artefact.verify_payload(b"Hello").is_err());
        // Rejects wrong content of same byte length
        let wrong_same_len = vec![0xAAu8; real_payload.len()];
        assert!(matches!(
            artefact.verify_payload(&wrong_same_len),
            Err(WebError::DigestMismatch { .. })
        ));
        // Accepts exact matching payload
        assert!(artefact.verify_payload(real_payload).is_ok());
    }
}
