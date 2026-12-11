//! Proof-carrying type and structural checkpoint format classifier for verified OPFS model directories (`L66.4`, `L67.4.8`, `L191.B`).

use std::fmt;

use flm_common::hf_manifest::{
    EXCLUDED_OPTIMIZER_SUBSTR, EXCLUDED_RNG_STATE_SUBSTR, EXCLUDED_SCALER_SUBSTR,
    EXCLUDED_SCHEDULER_SUBSTR, EXCLUDED_TRAINING_ARGS_SUBSTR, EXT_SAFETENSORS,
    FILE_CHAT_TEMPLATE_JINJA, FILE_SAFETENSORS_INDEX_JSON, FILE_TOKENIZER_CONFIG_JSON,
    FILE_TOKENIZER_JSON, PATH_TRAVERSAL_SUBSTR,
};
use flm_get::{
    extract_shard_index, is_gguf_file, is_mmproj_file,
    strata_pack::{
        STRATA_DIR_SCALES_PREFIX, STRATA_DIR_TOKENIZER_PREFIX, STRATA_FILE_EXPERTS_BIN,
        STRATA_FILE_INDEX_TXT, STRATA_FILE_NATIVE_EXPERTS_TXT, STRATA_FILE_PLE_FP8_GGUF,
        STRATA_FILE_SKELETON_GGUF,
    },
};
use serde::{Deserialize, Serialize};

use crate::{
    error::{Result, WebError},
    hf_hub::OPFS_PATH_SEPARATOR,
    manifest::{VerifiedManifest, VerifiedManifestExt},
    opfs_handle::query_opfs_file_size,
    storage::{OpfsHandleMultiplexer, shared_worker_opfs_multiplexer},
};

const FORMAT_WIRE_SAFETENSORS: &str = "safetensors";
const FORMAT_WIRE_GGUF: &str = "gguf";
const FORMAT_WIRE_STRATA_PACK: &str = "strata_pack";

const SIDECAR_PREROUTER_PREFIX: &str = "prerouter";
const SIDECAR_LORA_PREFIX: &str = "lora";
const SIDECAR_ADAPTER_MODEL_SUBSTR: &str = "adapter_model";

const STRATA_PLE_PREFIX: &str = "ple-";
const GGUF_DOT_SUFFIX: &str = ".gguf";
const SCALE_LAYER_PREFIX: &str = "l";
const SCALE_F32_SUFFIX: &str = ".f32";

/// Checkpoint container format classified 100% structurally from repository or OPFS file paths (`L191.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpfsCheckpointFormat {
    /// Standard `config.json` + single or sharded `.safetensors` weights.
    SafeTensors,
    /// Standalone or split `.gguf` language-model weights (excluding `mmproj*` sidecars and Strata packs).
    Gguf,
    /// Multi-file Strata latent-MoE pack (`model-skeleton.gguf`, `experts.bin`, `native_experts.txt`, `index.txt`).
    StrataPack,
}

impl OpfsCheckpointFormat {
    /// Canonical lowercase wire identifier for this checkpoint format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SafeTensors => FORMAT_WIRE_SAFETENSORS,
            Self::Gguf => FORMAT_WIRE_GGUF,
            Self::StrataPack => FORMAT_WIRE_STRATA_PACK,
        }
    }

    /// Classify a checkpoint's format strictly from its relative file paths (`L191.B`).
    ///
    /// - **`StrataPack`**: contains `model-skeleton.gguf`, `experts.bin`, `native_experts.txt`, and `index.txt`.
    ///   If any Strata-specific core marker (`model-skeleton.gguf`, `experts.bin`, or `native_experts.txt`)
    ///   is present without the remaining required Strata files, returns [`WebError::Manifest`] rather
    ///   than misclassifying `model-skeleton.gguf` as [`Self::Gguf`].
    /// - **`SafeTensors`**: contains at least one base `.safetensors` weight shard or
    ///   `model.safetensors.index.json` (`config.json` is validated when mounting the engine).
    /// - **`Gguf`**: contains at least one primary non-`mmproj` `.gguf` weight file.
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if path traversal is detected, a Strata layout is
    /// incomplete, or no supported language-model weight files are present (e.g. `mmproj-*.gguf` alone).
    pub fn detect_from_paths<I, S>(paths: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut has_strata_skeleton = false;
        let mut has_strata_experts_bin = false;
        let mut has_strata_native_experts = false;
        let mut has_strata_index_txt = false;
        let mut has_safetensors_index = false;
        let mut has_base_safetensors = false;
        let mut has_primary_gguf = false;

        for raw_path in paths {
            let clean = sanitize_logical_rel_path(raw_path.as_ref())?;
            if clean.is_empty() {
                continue;
            }
            let lower = clean.to_ascii_lowercase();
            if lower == STRATA_FILE_SKELETON_GGUF {
                has_strata_skeleton = true;
            } else if lower == STRATA_FILE_EXPERTS_BIN {
                has_strata_experts_bin = true;
            } else if lower == STRATA_FILE_NATIVE_EXPERTS_TXT {
                has_strata_native_experts = true;
            } else if lower == STRATA_FILE_INDEX_TXT {
                has_strata_index_txt = true;
            }

            if !clean.contains('/') && lower == FILE_SAFETENSORS_INDEX_JSON {
                has_safetensors_index = true;
            }

            if lower.ends_with(EXT_SAFETENSORS)
                && !VerifiedOpfsModelDir::is_sidecar_adapter_safetensors(clean)
                && !is_excluded_training_safetensors(clean)
            {
                has_base_safetensors = true;
            }

            if is_primary_gguf_weight_file(clean) {
                has_primary_gguf = true;
            }
        }

        if has_strata_skeleton || has_strata_experts_bin || has_strata_native_experts {
            let mut missing = Vec::new();
            if !has_strata_skeleton {
                missing.push(STRATA_FILE_SKELETON_GGUF);
            }
            if !has_strata_experts_bin {
                missing.push(STRATA_FILE_EXPERTS_BIN);
            }
            if !has_strata_native_experts {
                missing.push(STRATA_FILE_NATIVE_EXPERTS_TXT);
            }
            if !has_strata_index_txt {
                missing.push(STRATA_FILE_INDEX_TXT);
            }
            if missing.is_empty() {
                return Ok(Self::StrataPack);
            }
            return Err(WebError::Manifest(format!(
                "Incomplete StrataPack checkpoint: missing required file(s) [{}]",
                missing.join(", ")
            )));
        }

        if has_base_safetensors || has_safetensors_index {
            return Ok(Self::SafeTensors);
        }

        if has_primary_gguf {
            return Ok(Self::Gguf);
        }

        Err(WebError::Manifest(
            "No supported SafeTensors, GGUF, or StrataPack checkpoint weights found".to_owned(),
        ))
    }
}

impl fmt::Display for OpfsCheckpointFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns `true` if `relative_path` names a training state `.safetensors` artefact rather than inference weights.
#[must_use]
pub fn is_excluded_training_safetensors(relative_path: &str) -> bool {
    let basename = relative_path
        .rsplit('/')
        .next()
        .unwrap_or(relative_path)
        .to_ascii_lowercase();
    basename.contains(EXCLUDED_OPTIMIZER_SUBSTR)
        || basename.contains(EXCLUDED_TRAINING_ARGS_SUBSTR)
        || basename.contains(EXCLUDED_SCHEDULER_SUBSTR)
        || basename.contains(EXCLUDED_SCALER_SUBSTR)
        || basename.contains(EXCLUDED_RNG_STATE_SUBSTR)
}

/// Returns `true` if `relative_path` names a Strata Per-Layer Embedding table (`ple-fp8.gguf` or `ple-*.gguf`).
#[must_use]
pub fn is_strata_ple_gguf_file(relative_path: &str) -> bool {
    let trimmed = relative_path
        .trim()
        .trim_start_matches("./")
        .trim_start_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    lower == STRATA_FILE_PLE_FP8_GGUF
        || (!lower.contains('/')
            && lower.starts_with(STRATA_PLE_PREFIX)
            && lower.ends_with(GGUF_DOT_SUFFIX))
}

/// Returns `true` if `relative_path` names a primary language-model `.gguf` weight shard.
///
/// Excludes `mmproj*` projectors, `model-skeleton.gguf`, `ple-*.gguf`, and auxiliary
/// speculative-decoding sidecars such as `mtp/*`, `*-mtp.gguf`, `mtp-*.gguf`, `*-dflash-*.gguf`,
/// and `dflash-*.gguf`.
#[must_use]
pub fn is_primary_gguf_weight_file(relative_path: &str) -> bool {
    let trimmed = relative_path
        .trim()
        .trim_start_matches("./")
        .trim_start_matches('/');
    if trimmed.is_empty()
        || trimmed.contains(PATH_TRAVERSAL_SUBSTR)
        || !is_gguf_file(trimmed)
        || is_mmproj_file(trimmed)
        || flm_get::hub::is_auxiliary_gguf_sidecar(trimmed)
        || is_strata_ple_gguf_file(trimmed)
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(lower.as_str());
    basename != STRATA_FILE_SKELETON_GGUF
}

fn sanitize_logical_rel_path(raw: &str) -> Result<&str> {
    let trimmed = raw.trim().trim_start_matches("./").trim_start_matches('/');
    if trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(WebError::Manifest(format!(
            "Unsafe character in checkpoint path '{raw}'"
        )));
    }
    for seg in trimmed.split('/') {
        if seg == PATH_TRAVERSAL_SUBSTR {
            return Err(WebError::Manifest(format!(
                "Path traversal detected in checkpoint path '{raw}'"
            )));
        }
    }
    Ok(trimmed)
}

pub(crate) fn sanitize_directory_prefix(directory_name: &str) -> String {
    directory_name
        .trim()
        .trim_matches('/')
        .replace(['/', ':'], OPFS_PATH_SEPARATOR)
}

fn parse_scale_layer_index(rel_path: &str) -> Option<usize> {
    let rest = rel_path.strip_prefix(STRATA_DIR_SCALES_PREFIX)?;
    let mid = rest
        .strip_prefix(SCALE_LAYER_PREFIX)?
        .strip_suffix(SCALE_F32_SUFFIX)?;
    if mid.is_empty() || !mid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match mid.parse::<usize>() {
        Ok(idx) => Some(idx),
        Err(err) => {
            tracing::debug!(path = %rel_path, error = %err, "Failed parsing Strata scale layer index");
            None
        }
    }
}

/// Proof-carrying type representing an OPFS directory that has been successfully
/// checked against the signed/verified `.flm_verified.json` manifest (`L67.4.8`, `L191.B`).
///
/// Because its constructor is restricted to the verification pass, an instance of
/// this type statically proves that the directory contents are verified, preventing
/// accidental loading of unverified or tampered checkpoint shards across `SafeTensors`,
/// `GGUF`, and `StrataPack` model formats.
///
/// ```rust
/// use flm_web::DownloadConfig;
/// let cfg = DownloadConfig::default();
/// assert!(cfg.max_retries >= 1);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedOpfsModelDir {
    /// The local OPFS directory name / prefix containing the verified checkpoint artefacts.
    directory_name: String,
    /// The verified manifest proving each artefact's size and digest.
    manifest: VerifiedManifest,
}

impl VerifiedOpfsModelDir {
    /// Internal constructor, callable ONLY by the verification pass in `download.rs` / `hf_hub` / `verified_dir.rs`.
    #[must_use]
    pub(crate) const fn from_verified_manifest(
        directory_name: String,
        manifest: VerifiedManifest,
    ) -> Self {
        Self {
            directory_name,
            manifest,
        }
    }

    /// Verify an OPFS model directory by reading and validating its `.flm_verified.json` (`schema_version == 1`)
    /// and confirming every listed artefact is present in OPFS with matching byte length (`L67.4.8`).
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] or [`WebError::Opfs`] if `.flm_verified.json` is missing, has a schema
    /// mismatch, or any listed artefact is missing or has a mismatched size.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn verify_in_opfs(directory_name: impl Into<String>) -> Result<Self> {
        let mux = shared_worker_opfs_multiplexer();
        Self::verify_in_opfs_with_multiplexer(directory_name, &mux).await
    }

    /// Verify an OPFS model directory reading its `.flm_verified.json` manifest through `multiplexer`
    /// and releasing the manifest handle immediately on completion (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] or [`WebError::Opfs`] if `.flm_verified.json` is missing,
    /// malformed, or any listed artefact is missing or has a mismatched size.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn verify_in_opfs_with_multiplexer(
        directory_name: impl Into<String>,
        multiplexer: &OpfsHandleMultiplexer,
    ) -> Result<Self> {
        let dir = directory_name.into();
        let prefix = sanitize_directory_prefix(&dir);
        let manifest_key = if prefix.is_empty() {
            VerifiedManifest::FILE_NAME.to_owned()
        } else {
            format!(
                "{prefix}{OPFS_PATH_SEPARATOR}{}",
                VerifiedManifest::FILE_NAME
            )
        };

        match query_opfs_file_size(&manifest_key).await? {
            Some(sz) if sz > 0 => {}
            _ => {
                return Err(WebError::Manifest(format!(
                    "Missing verified manifest '{manifest_key}' in OPFS for directory '{dir}'"
                )));
            }
        }

        let buf = multiplexer.read_all_bytes_ephemeral(&manifest_key).await?;

        let json_str = std::str::from_utf8(&buf).map_err(|err| {
            WebError::Manifest(format!("Invalid UTF-8 in verified manifest: {err}"))
        })?;
        let manifest = VerifiedManifest::from_json_str(json_str)?;
        let artefacts = manifest.artefacts();
        if artefacts.is_empty() {
            return Err(WebError::Manifest(format!(
                "Verified manifest for '{dir}' contains zero artefacts"
            )));
        }

        for artefact in &artefacts {
            let file_key = Self::resolve_opfs_key(&prefix, &artefact.relative_path);
            let Some(actual_size) = query_opfs_file_size(&file_key).await? else {
                return Err(WebError::Manifest(format!(
                    "Verified artefact '{}' missing in OPFS",
                    artefact.relative_path
                )));
            };
            if actual_size != artefact.size_bytes {
                return Err(WebError::Manifest(format!(
                    "Verified artefact '{}' size mismatch in OPFS: expected {}, got {actual_size}",
                    artefact.relative_path, artefact.size_bytes
                )));
            }
        }

        Ok(Self::from_verified_manifest(dir, manifest))
    }

    /// Access the verified directory name.
    #[must_use]
    pub fn directory_name(&self) -> &str {
        &self.directory_name
    }

    /// Access the verified manifest for this directory.
    #[must_use]
    pub const fn manifest(&self) -> &VerifiedManifest {
        &self.manifest
    }

    /// Classify the checkpoint format (`SafeTensors`, `Gguf`, or `StrataPack`) structurally from
    /// the verified files in this directory (`L191.B`).
    ///
    /// # Errors
    /// Returns [`WebError::Manifest`] if the verified files do not form a complete supported checkpoint.
    pub fn checkpoint_format(&self) -> Result<OpfsCheckpointFormat> {
        OpfsCheckpointFormat::detect_from_paths(self.relative_file_paths())
    }

    /// Return the sorted, normalized logical relative file paths of all verified artefacts in this directory.
    ///
    /// Transparently un-flattens `{prefix}__{nested}` OPFS keys (such as
    /// `Edge0__Edge0-120B-q3k__scales__l0.f32` -> `scales/l0.f32`) while preserving already-relative paths.
    #[must_use]
    pub fn relative_file_paths(&self) -> Vec<String> {
        let prefix = sanitize_directory_prefix(&self.directory_name);
        let mut paths: Vec<String> = self
            .manifest
            .artefacts()
            .into_iter()
            .map(|a| self.normalize_manifest_entry_path(&prefix, &a.relative_path))
            .collect();
        paths.sort();
        paths.dedup();
        paths
    }

    /// Returns `true` when `relative_path` corresponds to a verified artefact in this directory.
    #[must_use]
    pub fn has_file(&self, relative_path: &str) -> bool {
        let target_key = self.opfs_key_for_file(relative_path);
        let prefix = sanitize_directory_prefix(&self.directory_name);
        self.manifest
            .artefacts()
            .iter()
            .any(|a| Self::resolve_opfs_key(&prefix, &a.relative_path) == target_key)
    }

    /// Return `true` when `relative_path` names a sidecar `LoRA` or `Prerouter` adapter rather than
    /// a base model `.safetensors` weight shard.
    #[must_use]
    pub fn is_sidecar_adapter_safetensors(relative_path: &str) -> bool {
        let basename = relative_path
            .rsplit('/')
            .next()
            .unwrap_or(relative_path)
            .to_ascii_lowercase();
        basename.starts_with(SIDECAR_PREROUTER_PREFIX)
            || basename.starts_with(SIDECAR_LORA_PREFIX)
            || basename.contains(SIDECAR_ADAPTER_MODEL_SUBSTR)
    }

    /// Return the sorted list of base `.safetensors` weight shard relative paths in this verified directory
    /// (excluding sidecar `prerouter*`, `lora*`, and training optimizer files).
    #[must_use]
    pub fn safetensors_shard_paths(&self) -> Vec<String> {
        let mut paths: Vec<String> = self
            .relative_file_paths()
            .into_iter()
            .filter(|rel| {
                rel.to_ascii_lowercase().ends_with(EXT_SAFETENSORS)
                    && !Self::is_sidecar_adapter_safetensors(rel)
                    && !is_excluded_training_safetensors(rel)
            })
            .collect();
        paths.sort();
        paths
    }

    /// Return the sorted list of primary non-`mmproj` `.gguf` weight shard relative paths in this
    /// verified directory, ordered by split-shard index (`00001-of-00004`, ...) then path (`L191.B`).
    #[must_use]
    pub fn gguf_shard_paths(&self) -> Vec<String> {
        let mut paths: Vec<String> = self
            .relative_file_paths()
            .into_iter()
            .filter(|rel| is_primary_gguf_weight_file(rel))
            .collect();
        paths.sort_by(
            |a, b| match (extract_shard_index(a), extract_shard_index(b)) {
                (Some(ia), Some(ib)) => ia.cmp(&ib).then_with(|| a.cmp(b)),
                _ => a.cmp(b),
            },
        );
        paths
    }

    /// Return the relative path of an optional Strata PLE table (`ple-fp8.gguf` or `ple-*.gguf`) if verified.
    #[must_use]
    pub fn strata_ple_gguf_path(&self) -> Option<String> {
        self.relative_file_paths()
            .into_iter()
            .find(|rel| is_strata_ple_gguf_file(rel))
    }

    /// Return `(layer_idx, relative_path)` pairs for verified Strata `scales/l<layer_idx>.f32` files,
    /// sorted in ascending layer order (`L191.B`).
    #[must_use]
    pub fn strata_scale_paths(&self) -> Vec<(usize, String)> {
        let mut pairs: Vec<(usize, String)> = self
            .relative_file_paths()
            .into_iter()
            .filter_map(|rel| parse_scale_layer_index(&rel).map(|idx| (idx, rel)))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        pairs
    }

    /// Return relative paths of verified tokenizer assets (`tokenizer/*` and top-level tokenizer files).
    #[must_use]
    pub fn strata_tokenizer_paths(&self) -> Vec<String> {
        self.relative_file_paths()
            .into_iter()
            .filter(|rel| {
                let lower = rel.to_ascii_lowercase();
                lower.starts_with(STRATA_DIR_TOKENIZER_PREFIX)
                    || lower == FILE_TOKENIZER_JSON
                    || lower == FILE_TOKENIZER_CONFIG_JSON
                    || lower == FILE_CHAT_TEMPLATE_JINJA
            })
            .collect()
    }

    /// Return the relative path of an optional checkpoint `prerouter*.safetensors` sidecar if verified in OPFS.
    #[must_use]
    pub fn prerouter_safetensors_path(&self) -> Option<String> {
        self.relative_file_paths().into_iter().find(|rel| {
            let basename = rel.rsplit('/').next().unwrap_or(rel).to_ascii_lowercase();
            basename.starts_with(SIDECAR_PREROUTER_PREFIX) && basename.ends_with(EXT_SAFETENSORS)
        })
    }

    /// Resolve the OPFS key for a relative filename within this verified directory.
    #[must_use]
    pub fn opfs_key_for_file(&self, relative_path: &str) -> String {
        let prefix = sanitize_directory_prefix(&self.directory_name);
        Self::resolve_opfs_key(&prefix, relative_path)
    }

    fn normalize_manifest_entry_path(&self, prefix: &str, raw_path: &str) -> String {
        let trimmed = raw_path
            .trim()
            .trim_start_matches("./")
            .trim_start_matches('/');
        let dir_slash = self.directory_name.trim().trim_matches('/');
        if !dir_slash.is_empty()
            && let Some(after_dir) = trimmed.strip_prefix(dir_slash)
            && let Some(rel) = after_dir.strip_prefix('/')
        {
            return rel.to_owned();
        }
        if !prefix.is_empty() {
            let scoped_prefix = format!("{prefix}{OPFS_PATH_SEPARATOR}");
            if let Some(stripped) = trimmed.strip_prefix(&scoped_prefix) {
                if stripped.contains('/') {
                    return stripped.to_owned();
                }
                return stripped.replace(OPFS_PATH_SEPARATOR, "/");
            }
        }
        trimmed.to_owned()
    }

    fn resolve_opfs_key(prefix: &str, relative_path: &str) -> String {
        let clean_rel = relative_path
            .trim()
            .trim_start_matches("./")
            .trim_start_matches('/')
            .replace('/', OPFS_PATH_SEPARATOR);
        if prefix.is_empty() || clean_rel.starts_with(&format!("{prefix}{OPFS_PATH_SEPARATOR}")) {
            clean_rel
        } else {
            format!("{prefix}{OPFS_PATH_SEPARATOR}{clean_rel}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        manifest::ModelArtefact,
        opfs_handle::{clear_mock_files, lock_mock_test, register_mock_file},
    };

    const TEST_DIR: &str = "test_org/test_model";
    const TEST_PREFIX: &str = "test_org__test_model";
    const SHARD_A: &str = "model-00001-of-00002.safetensors";
    const SHARD_B: &str = "model-00002-of-00002.safetensors";
    const DUMMY_HASH: &str = "0101010101010101010101010101010101010101010101010101010101010101";

    fn setup_valid_manifest_json(artefacts: Vec<ModelArtefact>) -> String {
        let mut manifest = VerifiedManifest::new();
        for a in artefacts {
            manifest.add_verified(a);
        }
        manifest
            .to_json_string()
            .expect("serialize verified manifest")
    }

    #[tokio::test]
    async fn test_verify_in_opfs_missing_manifest_fails() {
        let _lock = lock_mock_test();
        clear_mock_files();

        let err = VerifiedOpfsModelDir::verify_in_opfs(TEST_DIR)
            .await
            .expect_err("missing manifest must fail verification");
        assert!(
            matches!(err, WebError::Manifest(ref msg) if msg.contains("Missing verified manifest")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn test_verify_in_opfs_missing_artefact_fails() {
        let _lock = lock_mock_test();
        clear_mock_files();

        let artefact = ModelArtefact::new(SHARD_A, 100, DUMMY_HASH);
        let manifest_json = setup_valid_manifest_json(vec![artefact]);
        let manifest_key = format!("{TEST_PREFIX}__{}", VerifiedManifest::FILE_NAME);
        register_mock_file(&manifest_key, manifest_json.into_bytes());

        let err = VerifiedOpfsModelDir::verify_in_opfs(TEST_DIR)
            .await
            .expect_err("missing artefact must fail verification");
        assert!(
            matches!(err, WebError::Manifest(ref msg) if msg.contains("missing in OPFS")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn test_verify_in_opfs_mismatched_artefact_size_fails() {
        let _lock = lock_mock_test();
        clear_mock_files();

        let artefact = ModelArtefact::new(SHARD_A, 100, DUMMY_HASH);
        let manifest_json = setup_valid_manifest_json(vec![artefact]);
        let manifest_key = format!("{TEST_PREFIX}__{}", VerifiedManifest::FILE_NAME);
        register_mock_file(&manifest_key, manifest_json.into_bytes());

        // Register shard with wrong size (50 bytes instead of 100)
        let shard_key = format!("{TEST_PREFIX}__{SHARD_A}");
        register_mock_file(&shard_key, vec![0u8; 50]);

        let err = VerifiedOpfsModelDir::verify_in_opfs(TEST_DIR)
            .await
            .expect_err("mismatched size must fail verification");
        assert!(
            matches!(err, WebError::Manifest(ref msg) if msg.contains("size mismatch in OPFS")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn test_verify_in_opfs_success_and_accessors() {
        let _lock = lock_mock_test();
        clear_mock_files();

        let art_b = ModelArtefact::new(SHARD_B, 64, DUMMY_HASH);
        let art_a = ModelArtefact::new(SHARD_A, 32, DUMMY_HASH);
        let art_lora = ModelArtefact::new("lora_sidecar.safetensors", 16, DUMMY_HASH);
        let art_pre = ModelArtefact::new("prerouter_sidecar.safetensors", 16, DUMMY_HASH);
        let art_cfg = ModelArtefact::new("config.json", 16, DUMMY_HASH);

        // Put shards out of order and include sidecar adapters to verify sorting & filtering
        let manifest_json =
            setup_valid_manifest_json(vec![art_b, art_lora, art_a, art_pre, art_cfg]);
        let manifest_key = format!("{TEST_PREFIX}__{}", VerifiedManifest::FILE_NAME);
        register_mock_file(&manifest_key, manifest_json.into_bytes());

        register_mock_file(&format!("{TEST_PREFIX}__{SHARD_A}"), vec![0u8; 32]);
        register_mock_file(&format!("{TEST_PREFIX}__{SHARD_B}"), vec![0u8; 64]);
        register_mock_file(
            &format!("{TEST_PREFIX}__lora_sidecar.safetensors"),
            vec![0u8; 16],
        );
        register_mock_file(
            &format!("{TEST_PREFIX}__prerouter_sidecar.safetensors"),
            vec![0u8; 16],
        );
        register_mock_file(&format!("{TEST_PREFIX}__config.json"), vec![0u8; 16]);

        let verified_dir = VerifiedOpfsModelDir::verify_in_opfs(TEST_DIR)
            .await
            .expect("verification should succeed");

        assert_eq!(verified_dir.directory_name(), TEST_DIR);
        assert_eq!(verified_dir.manifest().files.len(), 5);
        assert_eq!(
            verified_dir.checkpoint_format().expect("detect format"),
            OpfsCheckpointFormat::SafeTensors
        );
        assert_eq!(
            verified_dir.prerouter_safetensors_path().as_deref(),
            Some("prerouter_sidecar.safetensors")
        );

        let shards = verified_dir.safetensors_shard_paths();
        assert_eq!(shards, vec![SHARD_A.to_owned(), SHARD_B.to_owned()]);

        let key = verified_dir.opfs_key_for_file("config.json");
        assert_eq!(key, format!("{TEST_PREFIX}__config.json"));
        assert_eq!(
            verified_dir.opfs_key_for_file("scales/l0.f32"),
            format!("{TEST_PREFIX}__scales__l0.f32")
        );
        assert_eq!(
            verified_dir.opfs_key_for_file("tokenizer/vocab.json"),
            format!("{TEST_PREFIX}__tokenizer__vocab.json")
        );
    }

    #[test]
    fn test_is_primary_gguf_weight_file_excludes_mtp_and_dflash_sidecars() {
        assert!(is_primary_gguf_weight_file(
            "Ternary-Bonsai-2.5-27B-Q2_0.gguf"
        ));
        assert!(is_primary_gguf_weight_file(
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        ));
        for sidecar in [
            "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0_mtp.gguf",
            "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
            "MTP/dflash-Qwen4-35B-A3B-BF16.gguf",
            "dflash-Qwen4-35B-A3B-BF16.gguf",
            "Qwen4-35B-A3B-dflash-Q4_K_M.gguf",
            "mmproj-BF16.gguf",
        ] {
            assert!(
                !is_primary_gguf_weight_file(sidecar),
                "auxiliary sidecar '{sidecar}' must not be treated as primary GGUF weights"
            );
        }
    }
}
