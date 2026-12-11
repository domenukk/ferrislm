//! Exact model-aware multimodal delimiter injection and positional `PromptPlan` lowering
//! (`Track L208.B`, `Track L209.A`).
//!
//! Single Source of Truth shared across `flm-serve`, `flm-runtime` (`LocalBackend` powering
//! `flm-ffi`, `flm chat`, and `flm agent`), `flm-web`, and `flm-cli`.

#![forbid(unsafe_code)]

mod markers;
#[cfg(test)]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

pub use markers::{
    PendingMediaAttachment, SENTINEL_PREFIX, SENTINEL_SUFFIX, messages_have_inline_media,
    replace_inline_media_markers_in_text, sentinel_for_index,
    substitute_inline_media_markers_in_messages, substitute_media_parts_with_sentinels,
    text_has_inline_media_marker,
};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use crate::chat_template::{
    ChatMessage, ChatRole, ChatTemplate, ChatTemplateStyle, ContentPart, ThinkingOption,
};
use crate::{
    bpe::Tokenizer,
    plan::{
        MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
        PromptPlan,
    },
    workspace::EncodeOptions,
};

/// Default merged image grid `(1, 16, 16)` (`256` visual tokens).
///
/// Passes `PromptPlan::validate()` (non-zero dimensions), remains compatible with fixed
/// `VisionPatchProjector` harnesses, and automatically triggers `(0, 0)` dynamic
/// aspect-preserving resolution on all native vision towers (`Qwen3.5-VL`, `Gemma-4 Vision`,
/// `LFM3-VL`, `d1-Omni mmproj`).
pub const DEFAULT_IMAGE_GRID: MediaGrid = MediaGrid::new(1, 16, 16);

/// Default merged audio grid `(1, 1, 128)` (`128` `<|audio_pad|>` tokens).
///
/// Passes `PromptPlan::validate()` and triggers natural un-stretched frame-rate encoding (`0`)
/// on native audio towers (`Gemma-4` USM Conformer, `LFM3-Audio`).
pub const DEFAULT_AUDIO_GRID: MediaGrid = MediaGrid::new(1, 1, 128);

/// Default merged video grid `(4, 8, 8)` (`256` `<|video_pad|>` tokens).
pub const DEFAULT_VIDEO_GRID: MediaGrid = MediaGrid::new(4, 8, 8);

#[cfg(not(target_arch = "wasm32"))]
const FILE_CONFIG_JSON: &str = "config.json";
const PROBE_NONEXISTENT_TEXT: &str = "___flm_special_token_absent_probe___";

const IMAGE_START_CANDIDATES: &[&str] = &[
    "<|vision_start|>",
    "<|image>",
    "<start_of_image>",
    "<|image_start|>",
    "<|vision_bos|>",
    "<|img_start|>",
];
const IMAGE_END_CANDIDATES: &[&str] = &[
    "<|vision_end|>",
    "<image|>",
    "<end_of_image>",
    "<|image_end|>",
    "<|vision_eos|>",
    "<|img_end|>",
    "[IMG_END]",
];
const IMAGE_PLACEHOLDER_CANDIDATES: &[&str] = &[
    "<|image_pad|>",
    "<|image|>",
    "<image_soft_token>",
    "<image>",
    "[IMG]",
];
const VIDEO_START_CANDIDATES: &[&str] = &["<|vision_start|>", "<|video_start|>"];
const VIDEO_END_CANDIDATES: &[&str] = &["<|vision_end|>", "<|video_end|>"];
const VIDEO_PLACEHOLDER_CANDIDATES: &[&str] = &["<|video_pad|>", "<|video|>", "<video>"];
const AUDIO_DELIMITER_PAIRS: &[(&str, &str)] = &[
    ("<|audio_start|>", "<|audio_end|>"),
    ("<|audio>", "<audio|>"),
    ("<start_of_audio>", "<end_of_audio>"),
    ("<|audio_bos|>", "<|audio_eos|>"),
    ("<|audio_begin|>", "<|audio_stop|>"),
];
const AUDIO_PLACEHOLDER_CANDIDATES: &[&str] = &[
    "<|audio_pad|>",
    "<|audio|>",
    "<audio_soft_token>",
    "<audio>",
];

const AUDIO_MODEL_TYPE_HINTS: &[&str] = &["audio", "omni", "ultravox", "whisper"];

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct NestedVisionConfigTokens {
    #[serde(default)]
    default_output_length: Option<u16>,
    #[serde(default)]
    vision_soft_tokens_per_image: Option<u16>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
struct EmptyJsonObject {}

/// Presence representation for checkpoint `audio_config`, `audio_encoder_config`, or `audio_tower`
/// fields, supporting JSON objects (`{...}`), string encoder names (`"openai/whisper-..."`), and
/// boolean flags (`true` / `false`) without failing `config.json` deserialization (`P1-1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum AudioConfigPresence {
    Object(EmptyJsonObject),
    Name(String),
    Flag(bool),
}

impl AudioConfigPresence {
    fn is_present(&self) -> bool {
        match self {
            Self::Object(_) => true,
            Self::Name(name) => !name.trim().is_empty(),
            Self::Flag(enabled) => *enabled,
        }
    }

    const fn is_explicitly_disabled(&self) -> bool {
        matches!(self, Self::Flag(false))
    }
}

impl<'de> Deserialize<'de> for AudioConfigPresence {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PresenceVisitor;

        impl<'de> serde::de::Visitor<'de> for PresenceVisitor {
            type Value = AudioConfigPresence;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object, string encoder name, or boolean flag")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
                Ok(AudioConfigPresence::Flag(value))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(AudioConfigPresence::Name(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
                Ok(AudioConfigPresence::Name(value))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut field_count = 0usize;
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {
                    field_count = field_count.saturating_add(1);
                }
                tracing::trace!(field_count, "parsed multimodal audio config object");
                Ok(AudioConfigPresence::Object(EmptyJsonObject {}))
            }
        }

        deserializer.deserialize_any(PresenceVisitor)
    }
}

/// Strongly-typed multimodal special-token IDs parsed from checkpoint `config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalConfigTokens {
    /// Model family identifier (`qwen2_5_vl`, `qwen3_5`, `gemma4`, `gemma3`, `lfm3_omni`, etc.).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Qwen-VL / Qwen3.5 / Qwen4-VL `<|vision_start|>` token ID (`151652` or `248053`).
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    /// Qwen-VL / Qwen3.5 / Qwen4-VL `<|vision_end|>` token ID (`151653` or `248054`).
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
    /// Image placeholder token ID (`151655`, `248056`, Gemma-4 `258880`, Gemma-3 `262144`).
    #[serde(default)]
    pub image_token_id: Option<u32>,
    /// Video placeholder token ID (`151656`, `248057`).
    #[serde(default)]
    pub video_token_id: Option<u32>,
    /// Gemma begin-of-image token ID (`255999`).
    #[serde(default)]
    pub boi_token_id: Option<u32>,
    /// Gemma end-of-image token ID (`258882` on Gemma-4, `256000` on Gemma-3).
    #[serde(default)]
    pub eoi_token_id: Option<u32>,
    /// Gemma-4 begin-of-audio token ID (`256000`).
    #[serde(default)]
    pub boa_token_id: Option<u32>,
    /// Gemma-4 end-of-audio token ID (`258883`).
    #[serde(default)]
    pub eoa_token_id: Option<u32>,
    /// Audio placeholder token ID (Gemma-4 `258881`, Qwen-Audio `<|audio_pad|>`).
    #[serde(default)]
    pub audio_token_id: Option<u32>,
    /// Audio start boundary token ID (`<|audio_start|>` / `<|audio_bos|>`).
    #[serde(default)]
    pub audio_start_token_id: Option<u32>,
    /// Audio end boundary token ID (`<|audio_end|>` / `<|audio_eos|>`).
    #[serde(default)]
    pub audio_end_token_id: Option<u32>,
    /// Explicit soft visual token count per image (e.g. `280` on Gemma-4, `256` on Gemma-3).
    #[serde(default)]
    pub vision_soft_tokens_per_image: Option<u16>,
    #[serde(default)]
    vision_config: Option<NestedVisionConfigTokens>,
    #[serde(default)]
    audio_config: Option<AudioConfigPresence>,
    #[serde(default)]
    audio_encoder_config: Option<AudioConfigPresence>,
    #[serde(default)]
    audio_tower: Option<AudioConfigPresence>,
}

impl MultimodalConfigTokens {
    /// Parse [`MultimodalConfigTokens`] directly from raw `config.json` bytes (usable on `wasm32`
    /// and OPFS checkpoints as well as native filesystems).
    #[must_use]
    pub fn from_json_bytes(raw: &[u8]) -> Option<Self> {
        match serde_json::from_slice::<Self>(raw) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config.json bytes missing or non-standard multimodal token fields"
                );
                None
            }
        }
    }

    /// Parse [`MultimodalConfigTokens`] from `<model_dir>/config.json` when present.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_model_dir(model_dir: &Path) -> Option<Self> {
        let dir = if model_dir.is_file() {
            model_dir.parent()?
        } else {
            model_dir
        };
        let cfg_path = dir.join(FILE_CONFIG_JSON);
        if !cfg_path.is_file() {
            return None;
        }
        let raw = match std::fs::read(&cfg_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(
                    path = %cfg_path.display(),
                    error = %err,
                    "unable to read config.json for multimodal tokens"
                );
                return None;
            }
        };
        Self::from_json_bytes(&raw)
    }

    /// Return effective `vision_soft_tokens_per_image` from top-level or nested `vision_config`.
    #[must_use]
    pub fn effective_soft_tokens_per_image(&self) -> Option<u16> {
        self.vision_soft_tokens_per_image
            .or_else(|| {
                self.vision_config
                    .as_ref()
                    .and_then(|v| v.vision_soft_tokens_per_image)
            })
            .or_else(|| {
                self.vision_config
                    .as_ref()
                    .and_then(|v| v.default_output_length)
            })
            .filter(|&n| n > 0)
    }

    /// Return `true` when `config.json` declares audio encoder or audio boundary/placeholder tokens.
    #[must_use]
    pub fn has_audio_support(&self) -> bool {
        let explicit_audio_cfg = self
            .audio_config
            .as_ref()
            .is_some_and(AudioConfigPresence::is_present)
            || self
                .audio_encoder_config
                .as_ref()
                .is_some_and(AudioConfigPresence::is_present)
            || self
                .audio_tower
                .as_ref()
                .is_some_and(AudioConfigPresence::is_present);
        if explicit_audio_cfg {
            return true;
        }
        let explicitly_disabled = self
            .audio_config
            .as_ref()
            .is_some_and(AudioConfigPresence::is_explicitly_disabled)
            || self
                .audio_encoder_config
                .as_ref()
                .is_some_and(AudioConfigPresence::is_explicitly_disabled)
            || self
                .audio_tower
                .as_ref()
                .is_some_and(AudioConfigPresence::is_explicitly_disabled);
        if explicitly_disabled {
            return false;
        }
        let audio_model_type = self.model_type.as_deref().is_some_and(|mt| {
            let lower = mt.to_ascii_lowercase();
            AUDIO_MODEL_TYPE_HINTS.iter().any(|h| lower.contains(h))
        });
        if audio_model_type {
            return true;
        }
        // Vision-only checkpoints sharing a multimodal vocabulary (e.g. Gemma-4 26B/31B) declare
        // `vision_config` plus shared `boa_token_id`/`eoa_token_id`/`audio_token_id` without an
        // audio encoder config; do not infer audio support from shared vocab tokens alone (`P1-1`).
        if self.vision_config.is_some() {
            return false;
        }
        self.audio_token_id.is_some()
            || self.boa_token_id.is_some()
            || self.eoa_token_id.is_some()
            || self.audio_start_token_id.is_some()
            || self.audio_end_token_id.is_some()
    }
}

/// Token encoder callback (`(text, EncodeOptions) -> Result<Vec<u32>, String>`).
pub type EncodeTokenFn<'a> = &'a dyn Fn(&str, EncodeOptions) -> Result<Vec<u32>, String>;

/// Token decoder callback (`tokens -> Result<String, String>`).
pub type DecodeTokenFn<'a> = &'a dyn Fn(&[u32]) -> Result<String, String>;

/// Boundary and placeholder token IDs resolved for a single modality (`Image`, `Audio`, or `Video`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModalityDelimiters {
    /// Optional start delimiter token ID emitted immediately before `PlanSegment::Media`.
    pub start_id: Option<u32>,
    /// Optional placeholder token ID stored on `MediaSlot::placeholder_id` (used for Gemma-4 PLE
    /// and native single-token placeholder replacement).
    pub placeholder_id: Option<u32>,
    /// Optional end delimiter token ID emitted immediately after `PlanSegment::Media`.
    pub end_id: Option<u32>,
}

/// Resolved model-aware boundary tokens across `Image`, `Video`, and `Audio` modalities.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedMultimodalDelimiters {
    /// Image delimiters (`<|vision_start|>` / `<|vision_end|>`, Gemma `boi`/`eoi`, etc.).
    pub image: ModalityDelimiters,
    /// Video delimiters.
    pub video: ModalityDelimiters,
    /// Audio delimiters (`<|audio_start|>` / `<|audio_end|>`, Gemma `boa`/`eoa`, etc.).
    pub audio: ModalityDelimiters,
    /// Optional model-specified initial image token count (`vision_soft_tokens_per_image`).
    pub image_soft_tokens: Option<u16>,
}

impl ResolvedMultimodalDelimiters {
    /// Borrow [`ModalityDelimiters`] for `kind`.
    #[must_use]
    pub const fn for_kind(&self, kind: MediaKind) -> ModalityDelimiters {
        match kind {
            MediaKind::Image => self.image,
            MediaKind::Video => self.video,
            MediaKind::Audio => self.audio,
        }
    }

    /// Initial [`MediaGrid`] for a freshly lowered `kind` slot before encoder row-count refinement.
    #[must_use]
    pub const fn initial_grid_for_kind(&self, kind: MediaKind) -> MediaGrid {
        match kind {
            MediaKind::Image => match self.image_soft_tokens {
                Some(n) if n > 0 => MediaGrid::new(1, 1, n),
                _ => DEFAULT_IMAGE_GRID,
            },
            MediaKind::Audio => DEFAULT_AUDIO_GRID,
            MediaKind::Video => DEFAULT_VIDEO_GRID,
        }
    }

    /// Resolve delimiters directly from optional [`MultimodalConfigTokens`] and a [`Tokenizer`].
    #[must_use]
    pub fn resolve_for_tokenizer(
        config_tokens: Option<&MultimodalConfigTokens>,
        tokenizer: &dyn Tokenizer,
    ) -> Self {
        let encode_fn = |text: &str, opts: EncodeOptions| {
            tokenizer
                .encode_with_options(text, opts)
                .map_err(|err| err.to_string())
        };
        let decode_fn = |ids: &[u32]| tokenizer.decode(ids, false).map_err(|err| err.to_string());
        Self::resolve(config_tokens, &encode_fn, &decode_fn)
    }

    /// Resolve delimiters dynamically from optional `config.json` tokens plus tokenizer probes.
    #[must_use]
    pub fn resolve(
        config_tokens: Option<&MultimodalConfigTokens>,
        encode: EncodeTokenFn<'_>,
        decode: DecodeTokenFn<'_>,
    ) -> Self {
        let probe_absent =
            match encode(PROBE_NONEXISTENT_TEXT, EncodeOptions::TEMPLATE_CONTINUATION) {
                Ok(ids) => ids,
                Err(err) => {
                    tracing::trace!(error = %err, "tokenizer absent probe errored");
                    Vec::new()
                }
            };
        let lookup_first = |candidates: &[&str]| -> Option<u32> {
            for &cand in candidates {
                if let Some(id) = probe_single_special_token(cand, &probe_absent, encode, decode) {
                    return Some(id);
                }
            }
            None
        };
        let lookup_pair = |pairs: &[(&str, &str)]| -> Option<(u32, u32)> {
            for &(start_cand, end_cand) in pairs {
                if let (Some(s_id), Some(e_id)) = (
                    probe_single_special_token(start_cand, &probe_absent, encode, decode),
                    probe_single_special_token(end_cand, &probe_absent, encode, decode),
                ) {
                    return Some((s_id, e_id));
                }
            }
            None
        };

        let img_start = config_tokens
            .and_then(|c| c.boi_token_id.or(c.vision_start_token_id))
            .or_else(|| lookup_first(IMAGE_START_CANDIDATES));
        let img_end = config_tokens
            .and_then(|c| c.eoi_token_id.or(c.vision_end_token_id))
            .or_else(|| lookup_first(IMAGE_END_CANDIDATES));
        let img_placeholder = config_tokens
            .and_then(|c| c.image_token_id)
            .or_else(|| lookup_first(IMAGE_PLACEHOLDER_CANDIDATES));

        let vid_start = config_tokens
            .and_then(|c| c.vision_start_token_id.or(c.boi_token_id))
            .or_else(|| lookup_first(VIDEO_START_CANDIDATES));
        let vid_end = config_tokens
            .and_then(|c| c.vision_end_token_id.or(c.eoi_token_id))
            .or_else(|| lookup_first(VIDEO_END_CANDIDATES));
        let vid_placeholder = config_tokens
            .and_then(|c| c.video_token_id.or(c.image_token_id))
            .or_else(|| lookup_first(VIDEO_PLACEHOLDER_CANDIDATES));

        // Require paired `(start, end)` when probing tokenizer audio delimiters so models like
        // `d1-Omni-2B` (which defines `<|audio_start|>` without `<|audio_end|>` and wraps both
        // image and audio in `<|vision_start|>...<|vision_end|>`) fall back to the paired vision
        // delimiters instead of emitting an unpaired start token (`P0-5`).
        let cfg_aud_start = config_tokens.and_then(|c| c.boa_token_id.or(c.audio_start_token_id));
        let cfg_aud_end = config_tokens.and_then(|c| c.eoa_token_id.or(c.audio_end_token_id));
        let (aud_start, aud_end) = match (cfg_aud_start, cfg_aud_end) {
            (Some(s), Some(e)) => (Some(s), Some(e)),
            (Some(s), None) => (Some(s), img_end),
            (None, Some(e)) => (img_start, Some(e)),
            (None, None) => match lookup_pair(AUDIO_DELIMITER_PAIRS) {
                Some((s, e)) => (Some(s), Some(e)),
                None => match (img_start, img_end) {
                    (Some(vs), Some(ve)) => (Some(vs), Some(ve)),
                    _ => (None, None),
                },
            },
        };
        let aud_placeholder = config_tokens
            .and_then(|c| c.audio_token_id)
            .or_else(|| lookup_first(AUDIO_PLACEHOLDER_CANDIDATES));

        Self {
            image: ModalityDelimiters {
                start_id: img_start,
                placeholder_id: img_placeholder,
                end_id: img_end,
            },
            video: ModalityDelimiters {
                start_id: vid_start,
                placeholder_id: vid_placeholder,
                end_id: vid_end,
            },
            audio: ModalityDelimiters {
                start_id: aud_start,
                placeholder_id: aud_placeholder,
                end_id: aud_end,
            },
            image_soft_tokens: config_tokens
                .and_then(MultimodalConfigTokens::effective_soft_tokens_per_image),
        }
    }
}

fn probe_single_special_token(
    candidate: &str,
    probe_absent: &[u32],
    encode: EncodeTokenFn<'_>,
    decode: DecodeTokenFn<'_>,
) -> Option<u32> {
    let ids = match encode(candidate, EncodeOptions::TEMPLATE_CONTINUATION) {
        Ok(ids) => ids,
        Err(err) => {
            tracing::trace!(
                token = candidate,
                error = %err,
                "special token probe encode error"
            );
            return None;
        }
    };
    let [single_id] = ids.as_slice() else {
        return None;
    };
    if probe_absent == [*single_id] {
        return None;
    }
    match decode(&[*single_id]) {
        Ok(decoded) if decoded.trim() == candidate => Some(*single_id),
        Ok(_) => None,
        Err(err) => {
            tracing::trace!(
                token = candidate,
                error = %err,
                "special token probe decode error"
            );
            None
        }
    }
}

fn build_media_slot(
    attachment: &PendingMediaAttachment,
    delimiters: &ResolvedMultimodalDelimiters,
) -> MediaSlot {
    let delim = delimiters.for_kind(attachment.kind);
    let grid = delimiters.initial_grid_for_kind(attachment.kind);
    let source = match &attachment.inline_bytes {
        Some(bytes) if !bytes.is_empty() => MediaSource::Bytes(bytes.clone()),
        _ => MediaSource::StoreRef(attachment.media_ref.as_bytes()),
    };
    let mut slot = MediaSlot::new(
        attachment.media_ref.as_bytes(),
        attachment.kind,
        grid,
        source,
    );
    if let Some(placeholder_id) = delim.placeholder_id {
        slot = slot.with_placeholder_id(placeholder_id);
    }
    slot
}

const NEUTRAL_SEPARATOR_CANDIDATES: &[&str] = &["\n", " "];

fn needs_text_before_media(plan: &PromptPlan) -> bool {
    match plan.segments().last() {
        None | Some(PlanSegment::Media { .. }) => true,
        Some(seg) => seg.is_empty(),
    }
}

fn ensure_encoded_text_before_media(
    plan: &mut PromptPlan,
    encode: EncodeTokenFn<'_>,
    cached_sep: &mut Option<u32>,
) -> Result<(), String> {
    if needs_text_before_media(plan) {
        let sep = resolve_neutral_separator_token(encode, cached_sep)?;
        plan.push_token(sep);
    }
    Ok(())
}

fn resolve_neutral_separator_token(
    encode: EncodeTokenFn<'_>,
    cached: &mut Option<u32>,
) -> Result<u32, String> {
    if let Some(tok) = *cached {
        return Ok(tok);
    }
    for &candidate in NEUTRAL_SEPARATOR_CANDIDATES {
        let ids = encode(candidate, EncodeOptions::TEMPLATE_CONTINUATION).map_err(|err| {
            format!("failed to encode neutral media separator {candidate:?}: {err}")
        })?;
        if let Some(&tok) = ids.first() {
            *cached = Some(tok);
            return Ok(tok);
        }
    }
    Err(format!(
        "tokenizer produced zero tokens for neutral media separator candidates {NEUTRAL_SEPARATOR_CANDIDATES:?}"
    ))
}

#[derive(Default)]
struct ModalityCursors {
    image: usize,
    audio: usize,
    video: usize,
}

impl ModalityCursors {
    fn next_index(
        &mut self,
        kind: MediaKind,
        attachments: &[PendingMediaAttachment],
    ) -> Option<usize> {
        let cursor = match kind {
            MediaKind::Image => &mut self.image,
            MediaKind::Audio => &mut self.audio,
            MediaKind::Video => &mut self.video,
        };
        let mut idx = *cursor;
        while idx < attachments.len() {
            if attachments.get(idx).is_some_and(|a| a.kind == kind) {
                *cursor = idx.saturating_add(1);
                return Some(idx);
            }
            idx = idx.saturating_add(1);
        }
        None
    }
}

/// Splice [`PlanSegment::Media`] entries into `prompt_tokens` at native placeholder tokens.
///
/// Resolves a neutral text separator lazily via `encode` only when a media segment would otherwise
/// sit at the start, end, or immediately adjacent to another media segment without delimiters.
///
/// # Errors
/// Returns an error message string if a fallback separator cannot be encoded into at least one
/// token or if a media slot index overflows `u32`.
pub fn splice_media_at_placeholder_tokens(
    prompt_tokens: &[u32],
    attachments: &[PendingMediaAttachment],
    delimiters: &ResolvedMultimodalDelimiters,
    encode: EncodeTokenFn<'_>,
) -> Result<PromptPlan, String> {
    if attachments.is_empty() {
        return Ok(PromptPlan::from_tokens(prompt_tokens.to_vec()));
    }

    let slots: Vec<MediaSlot> = attachments
        .iter()
        .map(|att| build_media_slot(att, delimiters))
        .collect();

    let mut match_positions: Vec<(usize, usize)> = Vec::new();
    let mut cursors = ModalityCursors::default();

    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        let matched_kind = if delimiters.image.placeholder_id == Some(tok) {
            Some(MediaKind::Image)
        } else if delimiters.audio.placeholder_id == Some(tok) {
            Some(MediaKind::Audio)
        } else if delimiters.video.placeholder_id == Some(tok) {
            Some(MediaKind::Video)
        } else {
            None
        };
        if let Some(kind) = matched_kind
            && let Some(slot_idx) = cursors.next_index(kind, attachments)
        {
            match_positions.push((pos, slot_idx));
        }
    }

    let mut cached_fallback_sep: Option<u32> = None;
    if match_positions.len() == attachments.len() {
        let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
        for slot in slots {
            let _id = plan.add_media_slot(slot);
        }
        let mut token_cursor = 0usize;
        for &(pos, slot_idx) in &match_positions {
            if let Some(prefix) = prompt_tokens.get(token_cursor..pos) {
                plan.push_tokens(prefix);
            }
            let Some(att) = attachments.get(slot_idx) else {
                continue;
            };
            let delim = delimiters.for_kind(att.kind);
            if let Some(start_id) = delim.start_id
                && plan.ids().last().copied() != Some(start_id)
            {
                plan.push_token(start_id);
            }
            ensure_encoded_text_before_media(&mut plan, encode, &mut cached_fallback_sep)?;
            let grid = plan
                .media()
                .get(slot_idx)
                .map_or_else(|| delimiters.initial_grid_for_kind(att.kind), |s| s.grid);
            let slot_id_u32 = u32::try_from(slot_idx)
                .map_err(|err| format!("media slot index {slot_idx} overflows u32: {err}"))?;
            plan.push_media_segment(MediaSlotId::new(slot_id_u32), att.kind, grid);
            let next_existing = prompt_tokens.get(pos.saturating_add(1)).copied();
            if let Some(end_id) = delim.end_id
                && next_existing != Some(end_id)
            {
                plan.push_token(end_id);
            }
            token_cursor = pos.saturating_add(1);
        }
        if let Some(tail) = prompt_tokens.get(token_cursor..) {
            plan.push_tokens(tail);
        }
        if matches!(plan.segments().last(), Some(PlanSegment::Media { .. })) {
            let sep = resolve_neutral_separator_token(encode, &mut cached_fallback_sep)?;
            plan.push_token(sep);
        }
        return Ok(plan);
    }

    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
    for slot in slots {
        let _id = plan.add_media_slot(slot);
    }
    let split_pos = usize::from(!prompt_tokens.is_empty());
    if let Some(head) = prompt_tokens.get(..split_pos) {
        plan.push_tokens(head);
    }
    for (slot_idx, att) in attachments.iter().enumerate() {
        let delim = delimiters.for_kind(att.kind);
        if let Some(start_id) = delim.start_id {
            plan.push_token(start_id);
        }
        ensure_encoded_text_before_media(&mut plan, encode, &mut cached_fallback_sep)?;
        let grid = plan
            .media()
            .get(slot_idx)
            .map_or_else(|| delimiters.initial_grid_for_kind(att.kind), |s| s.grid);
        let slot_id_u32 = u32::try_from(slot_idx)
            .map_err(|err| format!("media slot index {slot_idx} overflows u32: {err}"))?;
        plan.push_media_segment(MediaSlotId::new(slot_id_u32), att.kind, grid);
        if let Some(end_id) = delim.end_id {
            plan.push_token(end_id);
        }
    }
    if let Some(tail) = prompt_tokens.get(split_pos..) {
        plan.push_tokens(tail);
    }
    if matches!(plan.segments().last(), Some(PlanSegment::Media { .. })) {
        let sep = resolve_neutral_separator_token(encode, &mut cached_fallback_sep)?;
        plan.push_token(sep);
    }
    Ok(plan)
}

/// Build an exact model-aware multimodal [`PromptPlan`] with explicit span-0 [`EncodeOptions`].
///
/// Uses `first_span_options` for span 0 and [`EncodeOptions::TEMPLATE_CONTINUATION`] for every
/// post-media continuation span so control tokens remain intact without duplicate BOS tokens.
///
/// # Errors
/// Returns an error message string if tokenization fails.
pub fn lower_sentinel_rendered_prompt_to_plan_with_first_span_options(
    rendered_with_sentinels: &str,
    attachments: &[PendingMediaAttachment],
    delimiters: &ResolvedMultimodalDelimiters,
    first_span_options: EncodeOptions,
    encode: EncodeTokenFn<'_>,
) -> Result<PromptPlan, String> {
    if attachments.is_empty() {
        let tokens = encode(rendered_with_sentinels, first_span_options)?;
        return Ok(PromptPlan::from_tokens(tokens));
    }

    let Some(spans) =
        markers::split_prompt_by_sentinels(rendered_with_sentinels, attachments.len())
    else {
        let tokens = encode(rendered_with_sentinels, first_span_options)?;
        return splice_media_at_placeholder_tokens(&tokens, attachments, delimiters, encode);
    };

    let mut plan = PromptPlan::new_empty(PositionPlan::Linear);
    for att in attachments {
        let _id = plan.add_media_slot(build_media_slot(att, delimiters));
    }

    let mut cached_fallback_sep: Option<u32> = None;
    for (idx, span) in spans.iter().enumerate() {
        let encode_opts = if idx == 0 {
            first_span_options
        } else {
            EncodeOptions::TEMPLATE_CONTINUATION
        };
        if !span.is_empty() {
            let mut span_tokens = encode(span, encode_opts)?;
            if idx > 0
                && let Some(prev_att) = attachments.get(idx.saturating_sub(1))
                && let Some(prev_end) = delimiters.for_kind(prev_att.kind).end_id
                && span_tokens.first().copied() == Some(prev_end)
                && plan.ids().last().copied() == Some(prev_end)
            {
                let _dup = span_tokens.remove(0);
            }
            plan.push_tokens(&span_tokens);
        }

        if let Some(att) = attachments.get(idx) {
            let delim = delimiters.for_kind(att.kind);
            if let Some(start_id) = delim.start_id
                && plan.ids().last().copied() != Some(start_id)
            {
                plan.push_token(start_id);
            }
            ensure_encoded_text_before_media(&mut plan, encode, &mut cached_fallback_sep)?;
            let grid = plan
                .media()
                .get(idx)
                .map_or_else(|| delimiters.initial_grid_for_kind(att.kind), |s| s.grid);
            let slot_id_u32 = u32::try_from(idx)
                .map_err(|err| format!("media slot index {idx} overflows u32: {err}"))?;
            plan.push_media_segment(MediaSlotId::new(slot_id_u32), att.kind, grid);
            if let Some(end_id) = delim.end_id {
                plan.push_token(end_id);
            }
        }
    }

    if matches!(plan.segments().last(), Some(PlanSegment::Media { .. })) {
        let sep = resolve_neutral_separator_token(encode, &mut cached_fallback_sep)?;
        plan.push_token(sep);
    }

    Ok(plan)
}

/// Build an exact model-aware multimodal [`PromptPlan`] from a sentinel-rendered prompt.
///
/// # Errors
/// Returns an error message string if tokenization fails.
pub fn lower_sentinel_rendered_prompt_to_plan(
    rendered_with_sentinels: &str,
    attachments: &[PendingMediaAttachment],
    delimiters: &ResolvedMultimodalDelimiters,
    encode: EncodeTokenFn<'_>,
) -> Result<PromptPlan, String> {
    lower_sentinel_rendered_prompt_to_plan_with_first_span_options(
        rendered_with_sentinels,
        attachments,
        delimiters,
        EncodeOptions::DEFAULT,
        encode,
    )
}

/// Build an exact model-aware multimodal [`PromptPlan`] for CLI commands (`flm run`).
///
/// # Errors
/// Returns [`flm_common::Error`] if template rendering or tokenization fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_cli_multimodal_prompt_plan(
    model_dir: &Path,
    tokenizer: &dyn Tokenizer,
    style: Option<ChatTemplateStyle>,
    thinking: ThinkingOption,
    prompt_text: &str,
    attachments: &[PendingMediaAttachment],
) -> flm_common::Result<PromptPlan> {
    let config_tokens = MultimodalConfigTokens::from_model_dir(model_dir);
    let encode_fn = |text: &str, opts: EncodeOptions| {
        tokenizer
            .encode_with_options(text, opts)
            .map_err(|e| e.to_string())
    };
    let delimiters =
        ResolvedMultimodalDelimiters::resolve_for_tokenizer(config_tokens.as_ref(), tokenizer);

    let mut user_parts = Vec::with_capacity(attachments.len().saturating_add(1));
    for (idx, _att) in attachments.iter().enumerate() {
        user_parts.push(ContentPart::Text(sentinel_for_index(idx)));
    }
    if !prompt_text.is_empty() {
        user_parts.push(ContentPart::Text(prompt_text.to_owned()));
    }

    let rendered = if let Some(chat_style) = style {
        let tpl = ChatTemplate::new()
            .with_style(chat_style)
            .with_thinking(thinking);
        let msg = ChatMessage::new(ChatRole::User, user_parts);
        tpl.render(&[msg], true)?
    } else {
        let mut raw = String::new();
        for (idx, _att) in attachments.iter().enumerate() {
            raw.push_str(&sentinel_for_index(idx));
        }
        raw.push_str(prompt_text);
        raw
    };

    lower_sentinel_rendered_prompt_to_plan(&rendered, attachments, &delimiters, &encode_fn)
        .map_err(flm_common::Error::Config)
}
