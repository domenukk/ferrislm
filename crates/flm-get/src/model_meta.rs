//! Rich model metadata extraction, human-readable spec formatting, and size-range parsing (`flm-get`).
#![forbid(unsafe_code)]

use serde::Deserialize;

use crate::{
    search::{
        FlmCompatibilityVerdict, HubGatedAccess, HubModelSummary, HubRepoAccessMetadata,
        HubRepoFilePresence, ModelSizeBucket, PARAMS_PER_BILLION, PARAMS_PER_MILLION,
        format_parameter_count,
    },
    search_wire::parse_param_token_from_text,
};

/// Tag prefix carrying a model's maximum context window in tokens (e.g. `"context_len:131072"`).
pub const TAG_PREFIX_CONTEXT_LEN: &str = "context_len:";
/// Tag prefix carrying the count of base `.safetensors` weight shards (e.g. `"shards:4"`).
pub const TAG_PREFIX_SHARD_COUNT: &str = "shards:";
/// Tag prefix carrying a concise model-card description extracted from `cardData`.
pub const TAG_PREFIX_CARD_SUMMARY: &str = "card_summary:";
/// Tag prefix carrying the upstream base model repository ID (e.g. `"base_model:Qwen/Qwen3-4B"`).
pub const TAG_PREFIX_BASE_MODEL: &str = "base_model:";
/// Tag prefix carrying comma-separated language codes (e.g. `"languages:en,zh"`).
pub const TAG_PREFIX_LANGUAGES: &str = "languages:";

const MAX_CARD_SUMMARY_CHARS: usize = 180;
const MAX_LANGUAGE_TAGS: usize = 4;
const MIN_VALID_CONTEXT_TOKENS: u64 = 256;
const MAX_REASONABLE_CONTEXT_TOKENS: u64 = 16_777_216;
const TOKENS_PER_K: u64 = 1024;
const TOKENS_PER_DECIMAL_K: u64 = 1000;
const TOKENS_PER_M: u64 = 1_048_576;
const TOKENS_PER_DECIMAL_M: u64 = 1_000_000;
const BYTES_PER_MB: u64 = 1_000_000;
const BYTES_PER_GB: u64 = 1_000_000_000;
const SPEC_SEPARATOR: &str = " \u{00B7} ";
const SAFETENSORS_EXT: &str = ".safetensors";
const PREFIX_LORA: &str = "lora";
const PREFIX_PREROUTER: &str = "prerouter";
const PREFIX_ADAPTER_MODEL: &str = "adapter_model";
const PREFIX_UPDATED: &str = "Updated ";
const LEADING_DOT_SLASH: &str = "./";
const GATED_MODE_FALSE: &str = "false";
const GATED_MODE_NONE: &str = "none";
const GATED_MODE_AUTO: &str = "auto";
const GATED_MODE_MANUAL: &str = "manual";

/// Wire representation of Hugging Face `/api/models?expand[]=gated` (`false`, `true`, `"auto"`, or `"manual"`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub(crate) enum HubGatedWire {
    Flag(bool),
    Mode(String),
}

impl HubGatedWire {
    #[must_use]
    pub(crate) fn to_access(&self) -> HubGatedAccess {
        match self {
            Self::Flag(false) => HubGatedAccess::Public,
            Self::Flag(true) => HubGatedAccess::Gated,
            Self::Mode(mode) => {
                let trimmed = mode.trim();
                if trimmed.is_empty()
                    || trimmed.eq_ignore_ascii_case(GATED_MODE_FALSE)
                    || trimmed.eq_ignore_ascii_case(GATED_MODE_NONE)
                {
                    HubGatedAccess::Public
                } else if trimmed.eq_ignore_ascii_case(GATED_MODE_AUTO) {
                    HubGatedAccess::Auto
                } else if trimmed.eq_ignore_ascii_case(GATED_MODE_MANUAL) {
                    HubGatedAccess::Manual
                } else {
                    HubGatedAccess::Gated
                }
            }
        }
    }
}

/// Derives [`HubRepoAccessMetadata`] from `/api/models` sibling filenames and `gated` field.
#[must_use]
pub(crate) fn extract_repo_access_metadata<'a>(
    sibling_paths: impl IntoIterator<Item = &'a str>,
    gated: Option<&HubGatedWire>,
) -> HubRepoAccessMetadata {
    let mut has_any_sibling = false;
    let mut has_config = false;
    let mut has_readme = false;
    for raw_path in sibling_paths {
        has_any_sibling = true;
        let normalized = raw_path
            .trim()
            .trim_start_matches(LEADING_DOT_SLASH)
            .trim_start_matches('/');
        if normalized == crate::model_card::MODEL_CONFIG_FILE {
            has_config = true;
        } else if normalized == crate::model_card::MODEL_CARD_FILE {
            has_readme = true;
        }
    }
    let (config_json, readme_md) = if has_any_sibling {
        (
            if has_config {
                HubRepoFilePresence::Present
            } else {
                HubRepoFilePresence::Absent
            },
            if has_readme {
                HubRepoFilePresence::Present
            } else {
                HubRepoFilePresence::Absent
            },
        )
    } else {
        (HubRepoFilePresence::Unknown, HubRepoFilePresence::Unknown)
    };
    HubRepoAccessMetadata {
        config_json,
        readme_md,
        gated: gated.map_or(HubGatedAccess::Public, HubGatedWire::to_access),
    }
}

/// Nested `text_config` fields returned by multimodal `config.json` payloads.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct HubTextConfigWire {
    #[serde(default)]
    pub(crate) max_position_embeddings: Option<u64>,
    #[serde(default)]
    pub(crate) model_max_length: Option<u64>,
    #[serde(default)]
    pub(crate) max_seq_len: Option<u64>,
    #[serde(default)]
    pub(crate) seq_length: Option<u64>,
    #[serde(default)]
    pub(crate) index_compress_ratio: Option<u64>,
}

/// Optional `auto_map` reference inside Hugging Face `config.json` summaries.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct HubAutoMapWire {
    #[serde(default, rename = "AutoConfig")]
    pub(crate) auto_config: Option<String>,
}

/// Marker confirming a JSON key is present while discarding its nested payload.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct PresentConfigMarker(#[serde(default)] serde::de::IgnoredAny);

/// Parameter-count summary block returned by Hugging Face `/api/models?expand[]=safetensors`.
#[derive(Debug, Deserialize)]
pub(crate) struct HubModelSafetensorsWire {
    #[serde(default)]
    pub(crate) total: Option<u64>,
    #[serde(default)]
    pub(crate) parameters: std::collections::BTreeMap<String, u64>,
}

/// Deserializes Hub YAML front-matter fields that may appear as either a string or string list.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum HubStringOrList {
    Single(String),
    List(Vec<String>),
}

impl HubStringOrList {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::List(v) => v,
        }
    }

    pub(crate) fn first_non_empty(&self) -> Option<&str> {
        match self {
            Self::Single(s) => {
                let t = s.trim();
                (!t.is_empty()).then_some(t)
            }
            Self::List(list) => list
                .iter()
                .map(String::as_str)
                .map(str::trim)
                .find(|s| !s.is_empty()),
        }
    }
}

/// Optional `cardData` YAML metadata object returned when `expand[]=cardData` is requested.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct HubCardDataWire {
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) summary: Option<String>,
    #[serde(default)]
    pub(crate) model_summary: Option<String>,
    #[serde(default)]
    pub(crate) base_model: Option<HubStringOrList>,
    #[serde(default)]
    pub(crate) license: Option<HubStringOrList>,
    #[serde(default)]
    pub(crate) language: Option<HubStringOrList>,
    #[serde(default)]
    pub(crate) pipeline_tag: Option<String>,
}

/// Resolves a validated context window length from primary or nested `text_config` fields.
#[must_use]
pub(crate) fn resolve_context_length(candidates: &[Option<u64>]) -> Option<u64> {
    candidates
        .iter()
        .copied()
        .flatten()
        .find(|&n| (MIN_VALID_CONTEXT_TOKENS..=MAX_REASONABLE_CONTEXT_TOKENS).contains(&n))
}

/// Counts primary `.safetensors` weight shards (excluding `lora*` and `prerouter*` sidecars).
#[must_use]
pub(crate) fn count_primary_safetensors_shards<S: AsRef<str>>(
    filenames: impl IntoIterator<Item = S>,
) -> Option<u32> {
    let mut count = 0u32;
    for item in filenames {
        let raw = item.as_ref();
        let base = raw.rsplit('/').next().unwrap_or(raw).to_ascii_lowercase();
        if base.ends_with(SAFETENSORS_EXT)
            && !base.starts_with(PREFIX_LORA)
            && !base.starts_with(PREFIX_PREROUTER)
            && !base.starts_with(PREFIX_ADAPTER_MODEL)
        {
            count = count.saturating_add(1);
        }
    }
    (count > 0).then_some(count)
}

/// Appends structured metadata tags from `cardData`, context length, and shard count into `tags`.
pub(crate) fn push_enriched_metadata_tags(
    tags: &mut Vec<String>,
    context_len: Option<u64>,
    shard_count: Option<u32>,
    card_data: Option<HubCardDataWire>,
) {
    if let Some(ctx) = context_len {
        push_unique_prefixed_tag(tags, TAG_PREFIX_CONTEXT_LEN, &ctx.to_string());
    }
    if let Some(shards) = shard_count {
        push_unique_prefixed_tag(tags, TAG_PREFIX_SHARD_COUNT, &shards.to_string());
    }
    let Some(card) = card_data else {
        return;
    };
    if let Some(lic) = card
        .license
        .as_ref()
        .and_then(HubStringOrList::first_non_empty)
    {
        let has_license = tags.iter().any(|t| t.trim().starts_with("license:"));
        if !has_license {
            tags.push(format!("license:{lic}"));
        }
    }
    if let Some(base) = card
        .base_model
        .as_ref()
        .and_then(HubStringOrList::first_non_empty)
    {
        let has_base = tags
            .iter()
            .any(|t| t.trim().starts_with(TAG_PREFIX_BASE_MODEL));
        if !has_base {
            tags.push(format!("{TAG_PREFIX_BASE_MODEL}{base}"));
        }
    }
    if let Some(langs) = card.language {
        let cleaned: Vec<String> = langs
            .into_vec()
            .into_iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s.len() <= 16)
            .take(MAX_LANGUAGE_TAGS)
            .collect();
        if !cleaned.is_empty() {
            push_unique_prefixed_tag(tags, TAG_PREFIX_LANGUAGES, &cleaned.join(","));
        }
    }
    let raw_desc = card.description.or(card.summary).or(card.model_summary);
    if let Some(desc) = raw_desc
        && let Some(sanitized) = sanitize_card_summary(&desc)
    {
        push_unique_prefixed_tag(tags, TAG_PREFIX_CARD_SUMMARY, &sanitized);
    }
}

pub(crate) fn push_unique_prefixed_tag(tags: &mut Vec<String>, prefix: &str, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    tags.retain(|existing| !existing.starts_with(prefix));
    tags.push(format!("{prefix}{trimmed}"));
}

fn sanitize_card_summary(raw: &str) -> Option<String> {
    let joined = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = joined.trim();
    if trimmed.len() < 12 {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("converted to mlx") || lower.contains("for apple silicon") {
        return None;
    }
    if trimmed.chars().count() <= MAX_CARD_SUMMARY_CHARS {
        return Some(trimmed.to_owned());
    }
    let head: String = trimmed.chars().take(MAX_CARD_SUMMARY_CHARS).collect();
    if let Some(end) = head.rfind(". ")
        && let Some(sentence) = head.get(..=end)
    {
        return Some(sentence.to_owned());
    }
    let cut = head.rfind(' ').unwrap_or(head.len());
    let mut out = head
        .get(..cut)
        .unwrap_or(&head)
        .trim_end_matches(|c: char| c.is_ascii_punctuation())
        .to_owned();
    out.push('\u{2026}');
    Some(out)
}

/// Formats a token context window concisely (`"128K ctx"`, `"256K ctx"`, `"1M ctx"`).
#[must_use]
pub fn format_context_length(tokens: u64) -> String {
    if tokens >= TOKENS_PER_M && tokens.is_multiple_of(TOKENS_PER_M) {
        format!("{}M ctx", tokens.div_euclid(TOKENS_PER_M))
    } else if tokens >= TOKENS_PER_DECIMAL_M && tokens.is_multiple_of(TOKENS_PER_DECIMAL_M) {
        format!("{}M ctx", tokens.div_euclid(TOKENS_PER_DECIMAL_M))
    } else if tokens >= TOKENS_PER_K && tokens.is_multiple_of(TOKENS_PER_K) {
        format!("{}K ctx", tokens.div_euclid(TOKENS_PER_K))
    } else if tokens >= TOKENS_PER_DECIMAL_K {
        format!("{}K ctx", tokens.div_euclid(TOKENS_PER_DECIMAL_K))
    } else {
        format!("{tokens} ctx")
    }
}

/// Formats a byte footprint concisely in decimal SI units (`"596 MB"`, `"2.6 GB"`, `"18.4 GB"`).
#[must_use]
pub fn format_disk_bytes(bytes: u64) -> String {
    if bytes >= BYTES_PER_GB {
        let tenths = bytes.saturating_add(50_000_000).div_euclid(100_000_000);
        format!("{}.{} GB", tenths.div_euclid(10), tenths.rem_euclid(10))
    } else {
        let mb = bytes
            .saturating_add(500_000)
            .div_euclid(BYTES_PER_MB)
            .max(1);
        format!("{mb} MB")
    }
}

/// Parses natural size range filters such as `"1b..8b"`, `"2b-12b"`, `"<=4b"`, or `">=30b"`.
#[must_use]
pub fn parse_custom_size_range(input: &str) -> Option<ModelSizeBucket> {
    let s = input.trim().to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("<=") {
        let max_p = parse_bound_params(rest)?;
        return Some(ModelSizeBucket::Custom {
            min_params: 0,
            max_params: max_p,
        });
    }
    if let Some(rest) = s.strip_prefix('<') {
        let max_p = parse_bound_params(rest)?;
        return Some(ModelSizeBucket::Custom {
            min_params: 0,
            max_params: max_p,
        });
    }
    if let Some(rest) = s.strip_prefix(">=") {
        let min_p = parse_bound_params(rest)?;
        return Some(ModelSizeBucket::Custom {
            min_params: min_p,
            max_params: u64::MAX,
        });
    }
    if let Some(rest) = s.strip_prefix('>') {
        let min_p = parse_bound_params(rest)?;
        return Some(ModelSizeBucket::Custom {
            min_params: min_p,
            max_params: u64::MAX,
        });
    }
    if let Some(rest) = s.strip_suffix('+') {
        let min_p = parse_bound_params(rest)?;
        return Some(ModelSizeBucket::Custom {
            min_params: min_p,
            max_params: u64::MAX,
        });
    }
    let (lhs, rhs) = s
        .split_once("..=")
        .or_else(|| s.split_once(".."))
        .or_else(|| s.split_once('-'))?;
    let min_p = parse_bound_params(lhs)?;
    let max_p = parse_bound_params(rhs)?;
    (min_p <= max_p).then_some(ModelSizeBucket::Custom {
        min_params: min_p,
        max_params: max_p,
    })
}

fn parse_bound_params(raw: &str) -> Option<u64> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    if t.ends_with('b') || t.ends_with('m') {
        return parse_param_token_from_text(t);
    }
    let whole: u64 = match t.parse() {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(raw_bound = t, %err, "failed to parse model size bound token as u64");
            return None;
        }
    };
    if (1..=1000).contains(&whole) {
        Some(whole.saturating_mul(PARAMS_PER_BILLION))
    } else if whole > 1000 {
        Some(whole.saturating_mul(PARAMS_PER_MILLION))
    } else {
        None
    }
}

impl HubModelSummary {
    /// Returns the model's maximum context window in tokens, when known from `config.json`.
    #[must_use]
    pub fn context_length(&self) -> Option<u64> {
        self.tags
            .iter()
            .find_map(|t| t.strip_prefix(TAG_PREFIX_CONTEXT_LEN))
            .and_then(|s| match s.trim().parse::<u64>() {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::debug!(tag_value = s, %err, "ignoring malformed context_len tag");
                    None
                }
            })
            .filter(|&v| v >= MIN_VALID_CONTEXT_TOKENS)
    }

    /// Returns a formatted context length badge (e.g. `"128K ctx"`, `"256K ctx"`), if known.
    #[must_use]
    pub fn formatted_context_length(&self) -> Option<String> {
        self.context_length().map(format_context_length)
    }

    /// Returns the count of primary `.safetensors` weight shards, when known from `siblings`.
    #[must_use]
    pub fn shard_count(&self) -> Option<u32> {
        self.tags
            .iter()
            .find_map(|t| t.strip_prefix(TAG_PREFIX_SHARD_COUNT))
            .and_then(|s| match s.trim().parse::<u32>() {
                Ok(val) => Some(val),
                Err(err) => {
                    tracing::debug!(tag_value = s, %err, "ignoring malformed shards tag");
                    None
                }
            })
            .filter(|&n| n > 0)
    }

    /// Returns a concise one-line description from the repository's `cardData`, if present.
    #[must_use]
    pub fn card_summary(&self) -> Option<&str> {
        self.tags
            .iter()
            .find_map(|t| t.strip_prefix(TAG_PREFIX_CARD_SUMMARY))
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Returns the upstream base model repository ID (e.g. `"Qwen/Qwen3-4B"`), if tagged.
    #[must_use]
    pub fn base_model(&self) -> Option<String> {
        for tag in &self.tags {
            if let Some(rest) = tag.trim().strip_prefix(TAG_PREFIX_BASE_MODEL) {
                let value = rest.rsplit(':').next().unwrap_or(rest).trim();
                if value.contains('/') && !value.is_empty() {
                    return Some(value.to_owned());
                }
            }
        }
        None
    }

    /// Returns the primary ISO language tags listed on the repository, if any.
    #[must_use]
    pub fn languages(&self) -> Vec<String> {
        if let Some(joined) = self
            .tags
            .iter()
            .find_map(|t| t.strip_prefix(TAG_PREFIX_LANGUAGES))
        {
            return joined
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        }
        Vec::new()
    }

    /// Returns the clean architecture identifier without internal wrapper text (e.g. `"qwen3_vl"`).
    #[must_use]
    pub fn architecture_label(&self) -> Option<String> {
        if let Some(mt) = self.model_type() {
            return Some(mt);
        }
        match &self.compatibility {
            FlmCompatibilityVerdict::Supported { arch }
            | FlmCompatibilityVerdict::SupportedQuantized { arch, .. } => Some(arch.clone()),
            FlmCompatibilityVerdict::InspectRequired
            | FlmCompatibilityVerdict::Unsupported { .. } => None,
        }
    }

    /// Returns a concise precision / quantization label (`"4-bit"`, `"8-bit"`, `"FP8"`, `"BF16"`).
    #[must_use]
    pub fn formatted_quantization(&self) -> Option<String> {
        match self.quantization_hint.as_deref() {
            Some("1bit") => Some("1-bit".to_owned()),
            Some("2bit") => Some("2-bit".to_owned()),
            Some("3bit") => Some("3-bit".to_owned()),
            Some("4bit") => Some("4-bit".to_owned()),
            Some("5bit") => Some("5-bit".to_owned()),
            Some("6bit") => Some("6-bit".to_owned()),
            Some("8bit") => {
                if self.tensor_dtypes().iter().any(|d| d.starts_with("F8")) {
                    Some("FP8".to_owned())
                } else {
                    Some("8-bit".to_owned())
                }
            }
            Some("bf16") => Some("BF16".to_owned()),
            Some("fp16") => Some("FP16".to_owned()),
            Some("f32") => Some("FP32".to_owned()),
            Some(other) if !other.trim().is_empty() => Some(other.to_ascii_uppercase()),
            _ => self.tensor_dtypes().into_iter().next(),
        }
    }

    /// Returns the formatted weight footprint (e.g. `"2.6 GB"`, `"596 MB"`), if known.
    #[must_use]
    pub fn formatted_disk_size(&self) -> Option<String> {
        self.estimated_disk_bytes
            .filter(|&b| b > 0)
            .map(format_disk_bytes)
    }

    /// Returns parameter count including active MoE parameters when applicable (`"35.0B (3.0B active)"`).
    #[must_use]
    pub fn formatted_params_with_active(&self) -> String {
        if let Some(active) = self.active_parameter_count() {
            let active_str = format_parameter_count(Some(active));
            format!("{} ({active_str} active)", self.formatted_params)
        } else {
            self.formatted_params.clone()
        }
    }

    /// Returns a short age string without prefix (`"today"`, `"3d ago"`, `"2mo ago"`).
    #[must_use]
    pub fn compact_age_label(&self) -> Option<String> {
        self.relative_updated_label().map(|s| {
            s.strip_prefix(PREFIX_UPDATED)
                .map_or_else(|| s.clone(), str::to_owned)
        })
    }

    /// Returns a concise modality summary (`"Omni"`, `"Vision+Video"`, `"Vision"`, `"Audio"`, `"Text"`).
    #[must_use]
    pub const fn modality_label(&self) -> &'static str {
        let m = &self.modalities;
        if m.supports_vision && m.supports_audio {
            "Omni"
        } else if m.supports_vision && m.supports_video {
            "Vision+Video"
        } else if m.supports_vision {
            "Vision"
        } else if m.supports_audio {
            "Audio"
        } else if m.supports_video {
            "Video"
        } else if m.supports_thinking {
            "Reasoning"
        } else {
            "Text"
        }
    }

    /// Formats a dense, factual specification line containing only real model attributes
    /// (e.g. `"35.0B (3.0B active) · 4-bit · 18.4 GB · 128K ctx · bailing_moe · apache-2.0"`).
    #[must_use]
    pub fn concise_spec_line(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(6);
        if self.parameter_count.is_some() {
            parts.push(self.formatted_params_with_active());
        }
        if let Some(q) = self.formatted_quantization() {
            parts.push(q);
        }
        if let Some(sz) = self.formatted_disk_size() {
            parts.push(sz);
        }
        if let Some(ctx) = self.formatted_context_length() {
            parts.push(ctx);
        }
        if let Some(arch) = self.architecture_label() {
            parts.push(arch);
        }
        if let Some(lic) = self.license() {
            parts.push(lic);
        }
        parts.join(SPEC_SEPARATOR)
    }
}
