//! Ollama registry client, manifest parsing, layer mapping, and model puller (`L144.B.2`, `L190.A`).
//!
//! Implements `ollama://[<host>/][<namespace>/]<model>[:<tag>]` support:
//! - 15-variant [`OllamaLayerKind`] mapping all `application/vnd.ollama.image.*` media types (including `draft`).
//! - Registry manifest querying (`/v2/<namespace>/<model>/manifests/<tag>`) defaulting to `registry.ollama.ai`.
//! - Resumable and deduplicated blob acquisition with SHA-256 validation.
//! - Materialization of loadable `.gguf` files (`model.gguf`, `mmproj.gguf`, `draft.gguf`, `adapter.gguf`).
//! - Translation and persistence of `template`, `params`, and `system` layers alongside `ollama_manifest.json`.
//! - Wiring of `projector`, `draft`, and `adapter` layers to model projector, speculative draft, and `LoRA` weights.

use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use serde::{Deserialize, Serialize};

#[cfg(target_arch = "wasm32")]
use crate::constants::WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED;
#[cfg(not(target_arch = "wasm32"))]
use crate::ollama_pull_io::execute_ollama_pull_with_progress;
use crate::{
    cancel::DownloadCancel,
    client::HubClient,
    error::{HubError, Result},
    hub::SelectedGguf,
    types::{HubDownloadProgress, RepoTreeEntry, TreeEntryType},
    uri::ModelSourceUri,
};

/// Canonical directory prefix for locally stored `ollama://` models (`L190.A`).
pub const OLLAMA_LOCAL_DIR_PREFIX: &str = "ollama_";
const OLLAMA_URI_PREFIX: &str = "ollama://";
const OLLAMA_DEFAULT_LOCAL_MODEL: &str = "model";
const OLLAMA_URI_SCHEME_SEP: &str = "://";

/// The 15 distinct layer media types defined by the Ollama OCI image specification (`L144.B.2`, `L190.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OllamaLayerKind {
    /// Model weights blob (GGUF format).
    Model,
    /// Chat template layer (Go template syntax translated to markdown template).
    Template,
    /// Sampling parameters and context configuration.
    Params,
    /// Default system prompt text.
    System,
    /// Multimodal projector weights (e.g. CLIP / vision projector).
    Projector,
    /// `LoRA` fine-tuning adapter weights.
    Adapter,
    /// Speculative decoding draft model weights (GGUF format).
    Draft,
    /// Model license text.
    License,
    /// Pre-defined seed or system messages.
    Messages,
    /// Prompt preamble template.
    Prompt,
    /// Tool definitions and function calling specifications.
    Tools,
    /// Vision encoder weights or configuration.
    Vision,
    /// Chunked split weights segment.
    Chunk,
    /// Container/image configuration metadata.
    Config,
    /// Nested child image manifest.
    Manifest,
}

impl OllamaLayerKind {
    /// All 15 variants in canonical order.
    pub const ALL: [Self; 15] = [
        Self::Model,
        Self::Template,
        Self::Params,
        Self::System,
        Self::Projector,
        Self::Adapter,
        Self::Draft,
        Self::License,
        Self::Messages,
        Self::Prompt,
        Self::Tools,
        Self::Vision,
        Self::Chunk,
        Self::Config,
        Self::Manifest,
    ];

    /// Canonical OCI media type string for this layer kind.
    #[must_use]
    pub const fn media_type(&self) -> &'static str {
        match self {
            Self::Model => "application/vnd.ollama.image.model",
            Self::Template => "application/vnd.ollama.image.template",
            Self::Params => "application/vnd.ollama.image.params",
            Self::System => "application/vnd.ollama.image.system",
            Self::Projector => "application/vnd.ollama.image.projector",
            Self::Adapter => "application/vnd.ollama.image.adapter",
            Self::Draft => "application/vnd.ollama.image.draft",
            Self::License => "application/vnd.ollama.image.license",
            Self::Messages => "application/vnd.ollama.image.messages",
            Self::Prompt => "application/vnd.ollama.image.prompt",
            Self::Tools => "application/vnd.ollama.image.tools",
            Self::Vision => "application/vnd.ollama.image.vision",
            Self::Chunk => "application/vnd.ollama.image.chunk",
            Self::Config => "application/vnd.ollama.image.config",
            Self::Manifest => "application/vnd.ollama.image.manifest",
        }
    }

    /// Parses a media type string into an [`OllamaLayerKind`].
    ///
    /// Accepts either the full `application/vnd.ollama.image.<kind>` form or the short `<kind>` name.
    ///
    /// # Errors
    /// Returns [`HubError::UnknownOllamaMediaType`] explicitly naming the unrecognized type string.
    pub fn from_media_type(s: &str) -> Result<Self> {
        let suffix = match s.strip_prefix("application/vnd.ollama.image.") {
            Some(stripped) => stripped,
            None => s,
        };
        match suffix {
            "model" => Ok(Self::Model),
            "template" => Ok(Self::Template),
            "params" => Ok(Self::Params),
            "system" => Ok(Self::System),
            "projector" => Ok(Self::Projector),
            "adapter" => Ok(Self::Adapter),
            "draft" => Ok(Self::Draft),
            "license" => Ok(Self::License),
            "messages" => Ok(Self::Messages),
            "prompt" => Ok(Self::Prompt),
            "tools" => Ok(Self::Tools),
            "vision" => Ok(Self::Vision),
            "chunk" => Ok(Self::Chunk),
            "config" => Ok(Self::Config),
            "manifest" => Ok(Self::Manifest),
            _ => Err(HubError::UnknownOllamaMediaType {
                media_type: s.to_owned(),
            }),
        }
    }
}

impl FromStr for OllamaLayerKind {
    type Err = HubError;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_media_type(s)
    }
}

impl fmt::Display for OllamaLayerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.media_type())
    }
}

/// A single layer entry in an Ollama registry manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaLayerDescriptor {
    /// OCI media type.
    #[serde(rename = "mediaType")]
    pub media_type: String,
    /// Digest of the layer blob, typically formatted as `sha256:<64-hex>`.
    pub digest: String,
    /// Size of the layer blob in bytes.
    pub size: u64,
    /// Optional provenance or source model reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
}

impl OllamaLayerDescriptor {
    /// Resolves the strongly-typed [`OllamaLayerKind`] of this descriptor.
    ///
    /// # Errors
    /// Returns [`HubError::UnknownOllamaMediaType`] if the media type is unrecognized.
    pub fn kind(&self) -> Result<OllamaLayerKind> {
        OllamaLayerKind::from_media_type(&self.media_type)
    }

    /// Returns the hex portion of the SHA-256 digest (without `sha256:` or `sha256-` prefix).
    #[must_use]
    pub fn sha256_hex(&self) -> &str {
        if let Some(stripped) = self.digest.strip_prefix("sha256:") {
            stripped
        } else if let Some(stripped) = self.digest.strip_prefix("sha256-") {
            stripped
        } else {
            &self.digest
        }
    }
}

/// Returns `true` if `s` is a valid 64-character ASCII hexadecimal SHA-256 digest.
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn has_forbidden_ollama_component(s: &str) -> bool {
    s == "."
        || s == ".."
        || s.contains("..")
        || s.contains('/')
        || s.contains('\\')
        || s.chars()
            .any(|ch| ch.is_control() || ch.is_whitespace() || matches!(ch, '@' | '?' | '#' | '%'))
}

const fn default_manifest_schema_version() -> u32 {
    2
}

/// Parsed Ollama registry manifest (`/v2/<namespace>/<model>/manifests/<tag>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaManifest {
    /// Schema version (usually 2).
    #[serde(rename = "schemaVersion", default = "default_manifest_schema_version")]
    pub schema_version: u32,
    /// Manifest media type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    /// Config layer descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<OllamaLayerDescriptor>,
    /// Ordered list of model layers.
    #[serde(default)]
    pub layers: Vec<OllamaLayerDescriptor>,
}

impl OllamaManifest {
    /// Parses and validates an Ollama manifest from JSON bytes.
    ///
    /// Validates all layer media types against the 15 known [`OllamaLayerKind`] variants.
    ///
    /// # Errors
    /// Returns [`HubError::Json`] on parse errors or [`HubError::UnknownOllamaMediaType`] on unknown media types.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let manifest: Self = serde_json::from_slice(bytes).map_err(|source| HubError::Json {
            context: "ollama_manifest".to_owned(),
            source,
        })?;
        for layer in &manifest.layers {
            let _kind = layer.kind()?;
        }
        if let Some(cfg) = &manifest.config
            && cfg.media_type.starts_with("application/vnd.ollama.image.")
        {
            let _kind = cfg.kind()?;
        }
        Ok(manifest)
    }
}

/// Parsed reference components for an Ollama model registry coordinate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaModelRef {
    /// Registry host (defaults to `registry.ollama.ai`).
    pub host: String,
    /// Model namespace (defaults to `library`).
    pub namespace: String,
    /// Model repository name.
    pub model: String,
    /// Image tag (defaults to `latest`).
    pub tag: String,
}

impl OllamaModelRef {
    /// Default registry host.
    pub const DEFAULT_HOST: &'static str = "registry.ollama.ai";
    /// Default namespace for official images.
    pub const DEFAULT_NAMESPACE: &'static str = "library";
    /// Default image tag.
    pub const DEFAULT_TAG: &'static str = "latest";

    /// Constructs an [`OllamaModelRef`] from a [`ModelSourceUri`].
    ///
    /// # Errors
    /// Returns [`HubError::InvalidUrl`] if the URI is not an Ollama scheme.
    pub fn from_uri(uri: &ModelSourceUri) -> Result<Self> {
        match uri {
            ModelSourceUri::Ollama {
                host,
                namespace,
                model,
                tag,
            } => {
                let h = host.as_deref().unwrap_or(Self::DEFAULT_HOST);
                let ns = namespace.as_deref().unwrap_or(Self::DEFAULT_NAMESPACE);
                let t = tag.as_deref().unwrap_or(Self::DEFAULT_TAG);
                let resolved_host = if h.is_empty() { Self::DEFAULT_HOST } else { h };
                let resolved_ns = if ns.is_empty() {
                    Self::DEFAULT_NAMESPACE
                } else {
                    ns
                };
                let resolved_tag = if t.is_empty() { Self::DEFAULT_TAG } else { t };

                if model.is_empty()
                    || !crate::uri::is_valid_ollama_host_authority(resolved_host)
                    || has_forbidden_ollama_component(resolved_host)
                    || has_forbidden_ollama_component(resolved_ns)
                    || has_forbidden_ollama_component(model)
                    || has_forbidden_ollama_component(resolved_tag)
                {
                    return Err(HubError::InvalidUrl {
                        url: uri.to_string(),
                        reason: "ollama URI contains path traversal, userinfo, or forbidden characters",
                    });
                }

                Ok(Self {
                    host: resolved_host.to_owned(),
                    namespace: resolved_ns.to_owned(),
                    model: model.clone(),
                    tag: resolved_tag.to_owned(),
                })
            }
            other => Err(HubError::InvalidUrl {
                url: other.to_string(),
                reason: "expected ollama:// URI scheme",
            }),
        }
    }

    /// Constructs the base URL for this registry host, considering endpoint overrides and loopback hosts.
    #[must_use]
    pub fn base_url(&self, endpoint_override: Option<&str>) -> String {
        if let Some(ov) = endpoint_override {
            let trimmed = ov.trim_end_matches('/');
            return trimmed.to_owned();
        }
        let host_only = if let Some(rest) = self.host.strip_prefix('[') {
            rest.split_once(']').map_or(rest, |(ip, _)| ip)
        } else {
            self.host
                .rsplit_once(':')
                .map_or(self.host.as_str(), |(h, _)| h)
        };
        let is_loopback = host_only == "127.0.0.1"
            || host_only == "::1"
            || host_only.eq_ignore_ascii_case("localhost");
        let scheme = if is_loopback { "http" } else { "https" };
        format!("{scheme}://{}", self.host)
    }

    /// Constructs the full manifest endpoint URL: `/v2/<namespace>/<model>/manifests/<tag>`.
    #[must_use]
    pub fn manifest_url(&self, endpoint_override: Option<&str>) -> String {
        format!(
            "{}/v2/{}/{}/manifests/{}",
            self.base_url(endpoint_override),
            self.namespace,
            self.model,
            self.tag
        )
    }

    /// Constructs the blob endpoint URL: `/v2/<namespace>/<model>/blobs/<digest>`.
    #[must_use]
    pub fn blob_url(&self, digest: &str, endpoint_override: Option<&str>) -> String {
        format!(
            "{}/v2/{}/{}/blobs/{}",
            self.base_url(endpoint_override),
            self.namespace,
            self.model,
            digest
        )
    }

    /// Returns the canonical local directory name for this Ollama model reference (`L190.A`).
    #[must_use]
    pub fn local_dir_name(&self) -> String {
        ollama_local_dir_name(&self.model, Some(&self.tag))
    }
}

/// Computes the canonical local directory name for an `ollama://` model and optional tag (`L190.A`).
///
/// Untagged models and `:latest` map to `ollama_<model>` (e.g. `ollama_gemma4`), while explicit
/// non-default tags preserve their tag suffix (`ollama_gemma4_e4b`, `ollama_gemma4_26b`) so
/// distinct quantizations or sizes never overwrite one another.
#[must_use]
pub fn ollama_local_dir_name(model: &str, tag: Option<&str>) -> String {
    let (raw_model, raw_tag) = match tag {
        Some(t) => (model, Some(t)),
        None => match model.split_once(':') {
            Some((m, t)) => (m, Some(t)),
            None => (model, None),
        },
    };
    let clean_model = raw_model.trim().replace(':', "_");
    let effective_model = if clean_model.is_empty() {
        OLLAMA_DEFAULT_LOCAL_MODEL
    } else {
        clean_model.as_str()
    };
    match raw_tag.map(str::trim) {
        Some(t) if !t.is_empty() && !t.eq_ignore_ascii_case(OllamaModelRef::DEFAULT_TAG) => {
            let clean_tag = t.replace(':', "_");
            format!("{OLLAMA_LOCAL_DIR_PREFIX}{effective_model}_{clean_tag}")
        }
        _ => format!("{OLLAMA_LOCAL_DIR_PREFIX}{effective_model}"),
    }
}

fn candidate_dir_names_for_model_tag(model: &str, tag: Option<&str>) -> Vec<String> {
    let clean_model = model.trim();
    if clean_model.is_empty() {
        return Vec::new();
    }
    let canonical = ollama_local_dir_name(clean_model, tag);
    let mut out = vec![canonical];
    let is_default_tag = tag
        .map(str::trim)
        .is_none_or(|t| t.is_empty() || t.eq_ignore_ascii_case(OllamaModelRef::DEFAULT_TAG));
    if is_default_tag {
        let explicit_latest = format!(
            "{OLLAMA_LOCAL_DIR_PREFIX}{clean_model}_{}",
            OllamaModelRef::DEFAULT_TAG
        );
        if !out.contains(&explicit_latest) {
            out.push(explicit_latest);
        }
    }
    out
}

/// Expands an Ollama model identifier (`gemma4:e4b`, `gemma4:latest`, `gemma4`,
/// `ollama://gemma4:e4b`, `ollama_gemma4_e4b`) into ordered local folder name candidates (`L190.A`).
///
/// For untagged or `:latest` identifiers, checks both `ollama_<model>` and `ollama_<model>_latest`.
/// Returns an empty vector for non-Ollama URI schemes or filesystem paths containing `/`.
#[must_use]
pub fn ollama_candidate_dir_names(input: &str) -> Vec<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with(OLLAMA_URI_PREFIX) {
        return match ModelSourceUri::parse(trimmed) {
            Ok(ModelSourceUri::Ollama { model, tag, .. }) => {
                candidate_dir_names_for_model_tag(&model, tag.as_deref())
            }
            Ok(_) => Vec::new(),
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    input = trimmed,
                    "Ignoring malformed ollama:// URI during candidate dir expansion"
                );
                Vec::new()
            }
        };
    }
    if trimmed.contains(OLLAMA_URI_SCHEME_SEP) || trimmed.contains('/') || trimmed.contains('\\') {
        return Vec::new();
    }
    if trimmed.starts_with(OLLAMA_LOCAL_DIR_PREFIX) {
        return vec![trimmed.to_owned()];
    }
    match trimmed.split_once(':') {
        Some((model, tag)) => candidate_dir_names_for_model_tag(model, Some(tag)),
        None => candidate_dir_names_for_model_tag(trimmed, None),
    }
}

impl ModelSourceUri {
    /// Returns the canonical local folder name for an `ollama://` URI (`L190.A`).
    ///
    /// Returns `None` for non-Ollama URIs (`hf://` or local paths).
    #[must_use]
    pub fn ollama_local_dir_name(&self) -> Option<String> {
        match self {
            Self::Ollama { model, tag, .. } => Some(ollama_local_dir_name(model, tag.as_deref())),
            Self::Hf { .. } | Self::Local { .. } => None,
        }
    }
}

/// Metadata and storage record for a downloaded Ollama model layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaDownloadedLayer {
    /// Strongly-typed layer kind.
    pub kind: OllamaLayerKind,
    /// Layer digest string (`sha256:<hex>`).
    pub digest: String,
    /// Size of layer blob in bytes.
    pub size: u64,
    /// Local filesystem path where the blob is stored.
    pub local_path: PathBuf,
    /// Whether the blob was already present on disk with matching SHA-256 digest.
    pub was_cached: bool,
}

/// The result of pulling an Ollama model repository (`L144.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct PulledOllamaModel {
    /// Parsed registry manifest.
    pub manifest: OllamaManifest,
    /// Local path to the main model weights blob (GGUF), if present.
    pub model_path: Option<PathBuf>,
    /// Translated Markdown template (`md_tmpl`) from `template` layer.
    pub template_md: Option<String>,
    /// Sampling defaults parsed from `params` layer.
    pub sampling_defaults: Option<flm_common::sampling::ModelSamplingDefaults>,
    /// Default system prompt extracted from `system` layer.
    pub system_prompt: Option<String>,
    /// Local path to multimodal projector blob (`projector` layer, materialized as `mmproj.gguf`).
    pub projector_path: Option<PathBuf>,
    /// Local path to `LoRA` adapter blob (`adapter` layer, materialized as `adapter.gguf`).
    pub adapter_path: Option<PathBuf>,
    /// Local path to speculative draft model weights (`draft` layer, materialized as `draft.gguf`).
    pub draft_path: Option<PathBuf>,
    /// All downloaded layers with metadata.
    pub layers: Vec<OllamaDownloadedLayer>,
    /// Number of bytes actually downloaded across the network in this pull.
    pub bytes_downloaded: u64,
}

/// Configuration options for pulling an Ollama model (`L144.B.2`).
#[derive(Debug, Clone)]
pub struct OllamaPullOptions {
    /// Whether to verify SHA-256 digests of downloaded blobs. Defaults to `true`.
    pub verify_digest: bool,
    /// Optional cooperative cancellation token.
    pub cancel: DownloadCancel,
}

impl Default for OllamaPullOptions {
    fn default() -> Self {
        Self {
            verify_digest: true,
            cancel: DownloadCancel::never(),
        }
    }
}

impl OllamaPullOptions {
    /// Sets whether to verify SHA-256 digests of downloaded blobs.
    #[must_use]
    pub const fn with_verify_digest(mut self, verify: bool) -> Self {
        self.verify_digest = verify;
        self
    }

    /// Sets the cooperative cancellation token.
    #[must_use]
    pub fn with_cancel(mut self, cancel: DownloadCancel) -> Self {
        self.cancel = cancel;
        self
    }
}

fn f64_to_f32(v: f64) -> f32 {
    let mag = std::time::Duration::try_from_secs_f64(v.abs()).map_or(0.0_f32, |d| d.as_secs_f32());
    if v.is_sign_negative() { -mag } else { mag }
}

fn u64_to_usize_opt(v: u64) -> Option<usize> {
    match usize::try_from(v) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(error = %err, v, "usize overflow in ollama params");
            None
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct OllamaParamsJsonDto {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<u64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    repeat_penalty: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    num_predict: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(default)]
    max_new_tokens: Option<u64>,
}

impl OllamaParamsJsonDto {
    fn into_sampling_defaults(self) -> flm_common::sampling::ModelSamplingDefaults {
        flm_common::sampling::ModelSamplingDefaults {
            temperature: self.temperature.map(f64_to_f32),
            top_p: self.top_p.map(f64_to_f32),
            top_k: self.top_k.and_then(u64_to_usize_opt),
            min_p: self.min_p.map(f64_to_f32),
            repetition_penalty: self
                .repeat_penalty
                .or(self.repetition_penalty)
                .map(f64_to_f32),
            max_new_tokens: self
                .num_predict
                .or(self.max_tokens)
                .or(self.max_new_tokens)
                .and_then(u64_to_usize_opt),
        }
    }
}

/// Parses an Ollama `params` layer into [`flm_common::sampling::ModelSamplingDefaults`].
///
/// Supports both JSON parameter dictionaries and Modelfile line-based `KEY VALUE` formats.
///
/// # Errors
/// Returns [`HubError::UnsupportedPlatform`] if text decoding fails.
pub fn parse_ollama_params(bytes: &[u8]) -> Result<flm_common::sampling::ModelSamplingDefaults> {
    match serde_json::from_slice::<OllamaParamsJsonDto>(bytes) {
        Ok(dto) => return Ok(dto.into_sampling_defaults()),
        Err(err) => {
            tracing::debug!(error = %err, "params layer is not JSON; trying line format");
        }
    }

    let text = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => {
            return Err(HubError::UnsupportedPlatform(format!(
                "invalid utf-8 in params layer: {err}"
            )));
        }
    };

    let mut defaults = flm_common::sampling::ModelSamplingDefaults::default();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let key = parts.next();
        let val_str = parts.next();
        if let (Some(k), Some(v)) = (key, val_str) {
            match k.to_ascii_lowercase().as_str() {
                "temperature" => match v.parse::<f32>() {
                    Ok(val) => defaults.temperature = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing temperature in params");
                    }
                },
                "top_p" => match v.parse::<f32>() {
                    Ok(val) => defaults.top_p = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing top_p in params");
                    }
                },
                "top_k" => match v.parse::<usize>() {
                    Ok(val) => defaults.top_k = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing top_k in params");
                    }
                },
                "min_p" => match v.parse::<f32>() {
                    Ok(val) => defaults.min_p = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing min_p in params");
                    }
                },
                "repeat_penalty" | "repetition_penalty" => match v.parse::<f32>() {
                    Ok(val) => defaults.repetition_penalty = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing repetition_penalty in params");
                    }
                },
                "num_predict" | "max_tokens" | "max_new_tokens" => match v.parse::<usize>() {
                    Ok(val) => defaults.max_new_tokens = Some(val),
                    Err(err) => {
                        tracing::debug!(error = %err, val = v, "Failed parsing max_tokens in params");
                    }
                },
                _ => {}
            }
        }
    }
    Ok(defaults)
}

/// Fetches the Ollama manifest for a given model reference from the registry.
///
/// # Errors
/// Returns [`HubError::Offline`] if offline mode is active, or [`HubError`] if network/JSON fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
    )
)]
pub async fn fetch_ollama_manifest(
    client: &HubClient,
    model_ref: &OllamaModelRef,
) -> Result<OllamaManifest> {
    let manifest_url = model_ref.manifest_url(client.config().endpoint_override.as_deref());
    if client.config().offline {
        return Err(HubError::Offline {
            url: manifest_url,
            reason: "offline airplane mode is active".to_owned(),
        });
    }

    let token = client.config().hub_token_for_url(&manifest_url);
    let bytes = client
        .transport()
        .get_json(&manifest_url, token.as_ref())
        .await?;
    OllamaManifest::parse(&bytes)
}

/// Resolves GGUF files and optional multimodal projector from an Ollama model reference (`L144.B.2`).
///
/// # Errors
/// Returns [`HubError`] if manifest fetching, parsing, or layer resolution fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "HubTransport BoxFuture is !Send on single-threaded wasm32"
    )
)]
pub async fn resolve_ollama_model_source(
    client: &HubClient,
    uri: &ModelSourceUri,
) -> Result<SelectedGguf> {
    let model_ref = OllamaModelRef::from_uri(uri)?;
    let manifest = fetch_ollama_manifest(client, &model_ref).await?;

    let mut model_layer: Option<&OllamaLayerDescriptor> = None;
    let mut mmproj_layer: Option<&OllamaLayerDescriptor> = None;

    for layer in &manifest.layers {
        match layer.kind()? {
            OllamaLayerKind::Model if model_layer.is_none() => {
                model_layer = Some(layer);
            }
            OllamaLayerKind::Projector if mmproj_layer.is_none() => {
                mmproj_layer = Some(layer);
            }
            _ => {}
        }
    }

    let Some(m) = model_layer else {
        return Err(HubError::EmptyRepository {
            repo: model_ref.model.clone(),
            revision: model_ref.tag,
        });
    };
    if !is_valid_sha256_hex(m.sha256_hex()) {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "invalid SHA-256 layer digest '{}' in Ollama manifest",
                m.digest
            ),
        });
    }
    if let Some(p) = mmproj_layer
        && !is_valid_sha256_hex(p.sha256_hex())
    {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "invalid SHA-256 projector digest '{}' in Ollama manifest",
                p.digest
            ),
        });
    }

    let model_entry = RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: m.sha256_hex().to_owned(),
        size: m.size,
        path: format!("blobs/sha256-{}", m.sha256_hex().to_ascii_lowercase()),
        lfs: Some(crate::types::LfsPointer {
            oid: m.sha256_hex().to_owned(),
            size: m.size,
            pointer_size: None,
        }),
    };

    let mmproj_file = mmproj_layer.map(|p| RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: p.sha256_hex().to_owned(),
        size: p.size,
        path: format!("blobs/sha256-{}", p.sha256_hex().to_ascii_lowercase()),
        lfs: Some(crate::types::LfsPointer {
            oid: p.sha256_hex().to_owned(),
            size: p.size,
            pointer_size: None,
        }),
    });

    Ok(SelectedGguf {
        model_files: vec![model_entry],
        mmproj_file,
        quant_tag: model_ref.tag,
    })
}

/// Pulls an Ollama model from a registry to a local destination directory with default options (`L144.B.2`).
///
/// # Errors
/// Returns [`HubError`] on network, verification, or I/O failure.
pub async fn pull_ollama_model(
    client: &HubClient,
    uri: &ModelSourceUri,
    dest_dir: &Path,
) -> Result<PulledOllamaModel> {
    pull_ollama_model_with_options(client, uri, dest_dir, &OllamaPullOptions::default()).await
}

/// Pulls an Ollama model from a registry with custom pull options (`L144.B.2`).
///
/// # Errors
/// Returns [`HubError::ChecksumMismatch`] if digest validation fails (and deletes the corrupt blob),
/// [`HubError::Offline`] if offline mode is active and blobs are missing, or [`HubError`] on I/O failure.
pub async fn pull_ollama_model_with_options(
    client: &HubClient,
    uri: &ModelSourceUri,
    dest_dir: &Path,
    options: &OllamaPullOptions,
) -> Result<PulledOllamaModel> {
    pull_ollama_model_with_progress(client, uri, dest_dir, options, |_progress| {}).await
}

/// Pulls an Ollama model from a registry, emitting [`HubDownloadProgress`] frames for manifest
/// fetch, per-layer transfers, completion (`Ready`), and terminal failure (`Failed`) (`L190.A`).
///
/// # Errors
/// Returns [`HubError::ChecksumMismatch`] if digest validation fails (and deletes the corrupt blob),
/// [`HubError::Offline`] if offline mode is active and blobs are missing, [`HubError::Cancelled`]
/// if `options.cancel` fires, or [`HubError`] on network/I/O failure.
#[cfg(not(target_arch = "wasm32"))]
pub async fn pull_ollama_model_with_progress(
    client: &HubClient,
    uri: &ModelSourceUri,
    dest_dir: &Path,
    options: &OllamaPullOptions,
    mut on_progress: impl FnMut(HubDownloadProgress),
) -> Result<PulledOllamaModel> {
    let outcome =
        execute_ollama_pull_with_progress(client, uri, dest_dir, options, &mut on_progress).await;
    if let Err(ref err) = outcome {
        on_progress(HubDownloadProgress::Failed {
            error: err.to_string(),
        });
    }
    outcome
}

/// Filesystem Ollama model pulls are unavailable on `wasm32`; browsers must use the OPFS
/// path of `flm-web` (`L84.D.3`).
///
/// # Errors
/// Returns [`HubError::Cancelled`] if `options.cancel` already fired, otherwise
/// [`HubError::UnsupportedPlatform`].
#[cfg(target_arch = "wasm32")]
pub fn pull_ollama_model_with_progress(
    _client: &HubClient,
    uri: &ModelSourceUri,
    _dest_dir: &Path,
    options: &OllamaPullOptions,
    mut on_progress: impl FnMut(HubDownloadProgress),
) -> std::future::Ready<Result<PulledOllamaModel>> {
    let model_ref = match OllamaModelRef::from_uri(uri) {
        Ok(parsed) => parsed,
        Err(err) => return std::future::ready(Err(err)),
    };
    let err = if options.cancel.is_cancelled() {
        HubError::Cancelled {
            repo: model_ref.model,
        }
    } else {
        HubError::UnsupportedPlatform(WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED.to_owned())
    };
    on_progress(HubDownloadProgress::Failed {
        error: err.to_string(),
    });
    std::future::ready(Err(err))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::ollama_pull_io::{OllamaLayerFetchOptions, fetch_or_load_ollama_layer_blob};

    #[tokio::test]
    async fn test_fetch_or_load_ollama_layer_blob_rejects_non_hex_traversal_digest() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let blobs_dir = temp_dir.path().join("blobs");
        tokio::fs::create_dir_all(&blobs_dir)
            .await
            .expect("create blobs_dir");

        let client = HubClient::new();
        let uri = ModelSourceUri::parse("ollama://llama3:latest").expect("parse uri");
        let model_ref = OllamaModelRef::from_uri(&uri).expect("model_ref");

        for malicious_digest in ["../../etc/passwd", "sha256:../../etc/passwd"] {
            let layer = OllamaLayerDescriptor {
                media_type: OllamaLayerKind::Model.media_type().to_owned(),
                digest: malicious_digest.to_owned(),
                size: 16,
                from: None,
            };
            let fetch_opts = OllamaLayerFetchOptions {
                verify_digest: true,
                needs_in_memory_bytes: false,
            };
            let err = fetch_or_load_ollama_layer_blob(
                &client,
                &model_ref,
                &layer,
                &blobs_dir,
                fetch_opts,
                |_done| {},
            )
            .await
            .expect_err("traversal digest must be rejected immediately");
            assert!(
                matches!(err, HubError::InvalidManifest { .. }),
                "expected InvalidManifest, got {err:?}"
            );
        }
        assert!(!is_valid_sha256_hex("../../etc/passwd"));
        assert!(is_valid_sha256_hex(&"a".repeat(64)));
    }

    #[test]
    fn test_ollama_local_dir_name_isolates_tags_and_maps_latest_consistently() {
        assert_eq!(ollama_local_dir_name("gemma4", None), "ollama_gemma4");
        assert_eq!(
            ollama_local_dir_name("gemma4", Some("latest")),
            "ollama_gemma4"
        );
        assert_eq!(
            ollama_local_dir_name("gemma4", Some("e4b")),
            "ollama_gemma4_e4b"
        );
        assert_eq!(
            ollama_local_dir_name("gemma4", Some("26b")),
            "ollama_gemma4_26b"
        );
        assert_eq!(
            ModelSourceUri::parse("ollama://gemma4:e4b")
                .expect("parse e4b")
                .ollama_local_dir_name()
                .as_deref(),
            Some("ollama_gemma4_e4b")
        );
        assert_eq!(
            ModelSourceUri::parse("ollama://gemma4:26b")
                .expect("parse 26b")
                .ollama_local_dir_name()
                .as_deref(),
            Some("ollama_gemma4_26b")
        );
        assert_eq!(
            ModelSourceUri::parse("ollama://gemma4:latest")
                .expect("parse latest")
                .ollama_local_dir_name()
                .as_deref(),
            Some("ollama_gemma4")
        );
        assert_eq!(
            ModelSourceUri::parse("ollama://gemma4")
                .expect("parse untagged")
                .ollama_local_dir_name()
                .as_deref(),
            Some("ollama_gemma4")
        );
        assert_eq!(
            ollama_candidate_dir_names("gemma4:e4b"),
            vec!["ollama_gemma4_e4b".to_owned()]
        );
        assert_eq!(
            ollama_candidate_dir_names("gemma4:26b"),
            vec!["ollama_gemma4_26b".to_owned()]
        );
        assert_eq!(
            ollama_candidate_dir_names("gemma4:latest"),
            vec![
                "ollama_gemma4".to_owned(),
                "ollama_gemma4_latest".to_owned()
            ]
        );
        assert_eq!(
            ollama_candidate_dir_names("ollama://gemma4:e4b"),
            vec!["ollama_gemma4_e4b".to_owned()]
        );
        assert_eq!(
            ollama_candidate_dir_names("hf://unsloth/Qwen3-GGUF:Q4_K_M"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn test_ollama_model_ref_rejects_traversal_and_forbidden_chars() {
        for bad_uri in [
            "ollama://../secret:latest",
            "ollama://library/../etc/passwd:latest",
            "ollama://library/model..name:latest",
            "ollama://library\\evil:latest",
            "ollama://library/model:../tag",
        ] {
            assert!(
                matches!(ModelSourceUri::parse(bad_uri), Err(_err)),
                "URI {bad_uri:?} must be rejected at parse time"
            );
        }

        let crafted = ModelSourceUri::Ollama {
            host: None,
            namespace: Some("..".to_owned()),
            model: "passwd".to_owned(),
            tag: None,
        };
        assert!(matches!(OllamaModelRef::from_uri(&crafted), Err(_err)));
    }
}
