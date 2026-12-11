//! Cloud model capability & pricing metadata inference and `/v1/models` probe caching.

use std::collections::BTreeMap;

use super::DEFAULT_CLOUD_MODEL_CONTEXT_TOKENS;
use crate::tiers::{CloudProviderPreset, ModelTierSlot};

/// Multimodal input capabilities for a cloud model endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CloudModalitySupport {
    /// Supports image/vision inputs.
    pub vision: bool,
    /// Supports audio inputs.
    pub audio: bool,
    /// Supports video inputs.
    pub video: bool,
}

/// Probed or baseline capability & pricing metadata for cloud model endpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferredCloudModelMetadata {
    /// Context window in tokens.
    pub context_window: u32,
    /// Multimodal input capabilities (vision, audio, video).
    pub modalities: CloudModalitySupport,
    /// Supports function/tool calling.
    pub supports_tools: bool,
    /// Supports reasoning/thinking tokens.
    pub supports_thinking: bool,
    /// Suggested cloud tier (`SmallCloud` vs `LargeCloud`).
    pub suggested_tier: ModelTierSlot,
    /// Probed input cost in USD per 1M tokens (`0.0` when unmeasured).
    pub cost_per_m_input_usd: f32,
    /// Probed output cost in USD per 1M tokens (`0.0` when unmeasured).
    pub cost_per_m_output_usd: f32,
}

impl InferredCloudModelMetadata {
    /// Returns whether vision input is supported.
    #[must_use]
    pub const fn supports_vision(&self) -> bool {
        self.modalities.vision
    }

    /// Returns whether audio input is supported.
    #[must_use]
    pub const fn supports_audio(&self) -> bool {
        self.modalities.audio
    }

    /// Returns whether video input is supported.
    #[must_use]
    pub const fn supports_video(&self) -> bool {
        self.modalities.video
    }
}

const KEY_DATA: &str = "data";
const KEY_MODELS: &str = "models";
const KEY_ID: &str = "id";
const KEY_NAME: &str = "name";
const KEY_MODELS_PREFIX: &str = "models/";
const KEY_INPUT_TOKEN_LIMIT: &str = "inputTokenLimit";
const KEY_MAX_CONTEXT_LENGTH: &str = "max_context_length";
const KEY_CONTEXT_LENGTH: &str = "context_length";
const KEY_CONTEXT_WINDOW: &str = "context_window";
const KEY_CAPABILITIES: &str = "capabilities";
const KEY_VISION: &str = "vision";
const KEY_AUDIO: &str = "audio";
const KEY_VIDEO: &str = "video";
const KEY_IMAGE: &str = "image";
const KEY_TOOLS: &str = "tools";
const KEY_FUNCTION_CALLING: &str = "function_calling";
const KEY_THINKING: &str = "thinking";
const KEY_ARCHITECTURE: &str = "architecture";
const KEY_INPUT_MODALITIES: &str = "input_modalities";
const KEY_PRICING: &str = "pricing";
const KEY_PROMPT_PRICE: &str = "prompt";
const KEY_COMPLETION_PRICE: &str = "completion";
const SUBSTR_VL: &str = "vl";
const SUBSTR_PIXTRAL: &str = "pixtral";
const SUBSTR_LARGE: &str = "large";
const SUBSTR_4O: &str = "4o";
const SUBSTR_HAIKU: &str = "haiku";
const TOKENS_PER_MILLION: f32 = 1_000_000.0;
const PER_TOKEN_PRICE_THRESHOLD: f32 = 0.01;

fn probed_cloud_metadata_cache()
-> &'static std::sync::Mutex<BTreeMap<String, InferredCloudModelMetadata>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<BTreeMap<String, InferredCloudModelMetadata>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()))
}

fn cloud_cache_key(preset: CloudProviderPreset, model_id: &str) -> String {
    let clean = model_id
        .trim()
        .trim_start_matches(KEY_MODELS_PREFIX)
        .to_ascii_lowercase();
    format!("{}/{clean}", preset.as_str())
}

/// Registers live-probed `/v1/models` metadata for `(preset, model_id)`.
pub fn register_probed_cloud_model_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
    metadata: InferredCloudModelMetadata,
) {
    let key = cloud_cache_key(preset, model_id);
    let mut guard = probed_cloud_metadata_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.insert(key, metadata);
}

/// Caches live-probed `/v1/models` metadata for `(preset, model_id)`.
pub fn cache_probed_cloud_model_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
    metadata: InferredCloudModelMetadata,
) {
    register_probed_cloud_model_metadata(preset, model_id, metadata);
}

/// Looks up live-probed `/v1/models` metadata previously recorded for `(preset, model_id)`.
#[must_use]
pub fn lookup_probed_cloud_model_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
) -> Option<InferredCloudModelMetadata> {
    let key = cloud_cache_key(preset, model_id);
    let guard = probed_cloud_metadata_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.get(&key).copied()
}

fn classify_suggested_cloud_tier(lower_model_id: &str) -> ModelTierSlot {
    const SMALL_TIER_PATTERNS: [&str; 10] = [
        "flash",
        "haiku",
        "-mini",
        "_mini",
        "luna",
        "nano",
        "ministral",
        "small",
        "instant",
        "8b",
    ];
    if SMALL_TIER_PATTERNS
        .iter()
        .any(|pat| lower_model_id.contains(pat))
    {
        ModelTierSlot::SmallCloud
    } else {
        ModelTierSlot::LargeCloud
    }
}

fn find_v1_model_json_node<'a>(
    root: &'a serde_json::Value,
    clean_target: &str,
) -> Option<&'a serde_json::Value> {
    if root.get(KEY_INPUT_TOKEN_LIMIT).is_some()
        || root.get(KEY_MAX_CONTEXT_LENGTH).is_some()
        || root.get(KEY_CONTEXT_LENGTH).is_some()
        || root.get(KEY_CONTEXT_WINDOW).is_some()
    {
        return Some(root);
    }
    let array = root
        .get(KEY_DATA)
        .and_then(serde_json::Value::as_array)
        .or_else(|| root.get(KEY_MODELS).and_then(serde_json::Value::as_array))?;
    array.iter().find(|item| {
        let id_str = item
            .get(KEY_ID)
            .or_else(|| item.get(KEY_NAME))
            .and_then(serde_json::Value::as_str);
        match id_str {
            Some(s) => s
                .trim()
                .trim_start_matches(KEY_MODELS_PREFIX)
                .eq_ignore_ascii_case(clean_target),
            None => false,
        }
    })
}

fn apply_v1_model_capabilities(
    model_obj: &serde_json::Value,
    meta: &mut InferredCloudModelMetadata,
) {
    if let Some(caps) = model_obj
        .get(KEY_CAPABILITIES)
        .and_then(serde_json::Value::as_object)
    {
        if let Some(v) = caps.get(KEY_VISION).and_then(serde_json::Value::as_bool) {
            meta.modalities.vision = v;
        }
        if let Some(a) = caps.get(KEY_AUDIO).and_then(serde_json::Value::as_bool) {
            meta.modalities.audio = a;
        }
        if let Some(vid) = caps.get(KEY_VIDEO).and_then(serde_json::Value::as_bool) {
            meta.modalities.video = vid;
        }
        if let Some(t) = caps
            .get(KEY_FUNCTION_CALLING)
            .or_else(|| caps.get(KEY_TOOLS))
            .and_then(serde_json::Value::as_bool)
        {
            meta.supports_tools = t;
        }
    }
    if let Some(modalities) = model_obj
        .get(KEY_ARCHITECTURE)
        .and_then(|a| a.get(KEY_INPUT_MODALITIES))
        .and_then(serde_json::Value::as_array)
    {
        let mod_strs: Vec<&str> = modalities
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        meta.modalities.vision = mod_strs.iter().any(|m| *m == KEY_IMAGE || *m == KEY_VISION);
        meta.modalities.audio = mod_strs.contains(&KEY_AUDIO);
        meta.modalities.video = mod_strs.contains(&KEY_VIDEO);
    }
    if let Some(thinking) = model_obj
        .get(KEY_THINKING)
        .and_then(serde_json::Value::as_bool)
    {
        meta.supports_thinking = thinking;
    }
}

/// Parses a `/v1/models` JSON payload for `(preset, model_id)`, caches the probed metadata, and returns it.
#[must_use]
pub fn parse_v1_models_entry_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
    json_str: &str,
) -> Option<InferredCloudModelMetadata> {
    let root: serde_json::Value = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "invalid JSON in parse_v1_models_entry_metadata");
            return None;
        }
    };
    let clean_target = model_id.trim().trim_start_matches(KEY_MODELS_PREFIX);
    let model_obj = find_v1_model_json_node(&root, clean_target)?;

    let mut meta = unprobed_baseline_cloud_metadata(preset, clean_target);
    if let Some(ctx) = model_obj
        .get(KEY_INPUT_TOKEN_LIMIT)
        .or_else(|| model_obj.get(KEY_MAX_CONTEXT_LENGTH))
        .or_else(|| model_obj.get(KEY_CONTEXT_LENGTH))
        .or_else(|| model_obj.get(KEY_CONTEXT_WINDOW))
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| match u32::try_from(v) {
            Ok(u) if u > 0 => Some(u),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "context_window overflowed u32");
                None
            }
        })
    {
        meta.context_window = ctx;
    }
    apply_v1_model_capabilities(model_obj, &mut meta);
    if let Some(pricing) = model_obj
        .get(KEY_PRICING)
        .and_then(serde_json::Value::as_object)
    {
        if let Some(prompt_cost) = parse_json_price_per_m(pricing.get(KEY_PROMPT_PRICE)) {
            meta.cost_per_m_input_usd = prompt_cost;
        }
        if let Some(comp_cost) = parse_json_price_per_m(pricing.get(KEY_COMPLETION_PRICE)) {
            meta.cost_per_m_output_usd = comp_cost;
        }
    }
    register_probed_cloud_model_metadata(preset, clean_target, meta);
    Some(meta)
}

fn parse_json_price_per_m(val: Option<&serde_json::Value>) -> Option<f32> {
    let v = val?;
    let raw_str = match v.as_str() {
        Some(s) => s.trim().to_owned(),
        None => v.to_string(),
    };
    let per_tok = match raw_str.parse::<f32>() {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!(error = %err, "failed to parse pricing value as f32");
            return None;
        }
    };
    if per_tok <= 0.0 {
        return None;
    }
    Some(if per_tok < PER_TOKEN_PRICE_THRESHOLD {
        per_tok * TOKENS_PER_MILLION
    } else {
        per_tok
    })
}

fn unprobed_baseline_cloud_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
) -> InferredCloudModelMetadata {
    let lower = model_id.trim().to_ascii_lowercase();
    let suggested_tier = classify_suggested_cloud_tier(&lower);
    let vision = matches!(
        preset,
        CloudProviderPreset::Google | CloudProviderPreset::Anthropic
    ) || lower.contains(KEY_VISION)
        || lower.contains(SUBSTR_VL)
        || lower.contains(SUBSTR_PIXTRAL)
        || lower.contains(SUBSTR_LARGE)
        || lower.contains(SUBSTR_4O);
    let audio = matches!(preset, CloudProviderPreset::Google) || lower.contains(KEY_AUDIO);
    let video = matches!(preset, CloudProviderPreset::Google) || lower.contains(KEY_VIDEO);
    let supports_thinking = !lower.contains(SUBSTR_HAIKU);
    InferredCloudModelMetadata {
        context_window: DEFAULT_CLOUD_MODEL_CONTEXT_TOKENS,
        modalities: CloudModalitySupport {
            vision,
            audio,
            video,
        },
        supports_tools: true,
        supports_thinking,
        suggested_tier,
        cost_per_m_input_usd: 0.0,
        cost_per_m_output_usd: 0.0,
    }
}

/// Resolves cloud model metadata from the live `/v1/models` probe registry if available,
/// otherwise returning an unmeasured baseline (`cost_per_m_*_usd = 0.0`, `DEFAULT_CLOUD_MODEL_CONTEXT_TOKENS`).
#[must_use]
pub fn infer_known_cloud_model_metadata(
    preset: CloudProviderPreset,
    model_id: &str,
) -> InferredCloudModelMetadata {
    if let Some(probed) = lookup_probed_cloud_model_metadata(preset, model_id) {
        return probed;
    }
    unprobed_baseline_cloud_metadata(preset, model_id)
}
