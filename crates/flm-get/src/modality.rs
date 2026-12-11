//! Strongly typed modality and capability resolution for model checkpoints.

use flm_tokenizer::processor::ProcessorConfig;
use serde::{Deserialize, Serialize};

use crate::constants::{ALIAS_REPO_35B, SHORT_ALIAS_32B, SHORT_ALIAS_35B};

const VIDEO_CAPABLE_ARCHITECTURES: &[&str] = &[
    "Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniModel",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
    "LlavaNextVideoForConditionalGeneration",
];

#[derive(Debug, Default, Deserialize)]
struct PresentJsonField(#[serde(default)] serde::de::IgnoredAny);

#[derive(Debug, Default, Deserialize)]
struct RawModelConfigModalityProbe {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    vision_config: Option<PresentJsonField>,
    #[serde(default)]
    audio_config: Option<PresentJsonField>,
    #[serde(default)]
    audio_encoder_config: Option<PresentJsonField>,
    #[serde(default)]
    talker_config: Option<PresentJsonField>,
    #[serde(default)]
    fm_modules: Option<PresentJsonField>,
    #[serde(default)]
    fm_head_dim: Option<u64>,
    #[serde(default)]
    base_image_seq_len: Option<u64>,
    #[serde(default)]
    use_pixel_head: Option<bool>,
}

/// Typed `config.json` key-presence flags feeding [`ModelModalityCapabilities::apply_config_presence`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConfigModalityPresence {
    /// Presence of `vision_config`.
    pub has_vision_config: bool,
    /// Presence of `audio_config`.
    pub has_audio_config: bool,
    /// Presence of `audio_encoder_config` (e.g. `LiquidAI/d1-Omni-2B` / `LFM3-Omni`).
    pub has_audio_encoder_config: bool,
    /// Presence of `talker_config` (e.g. `Qwen3-TTS`).
    pub has_talker_config: bool,
    /// Presence of `fm_modules`, `fm_head_dim`, `use_pixel_head`, or `base_image_seq_len` (e.g. `SenseNova-U1.6-8B-MoT`).
    pub has_image_out_config: bool,
}

/// Modality and capability flags inferred from model configuration or typed processor configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelModalityCapabilities {
    /// True if the model checkpoint includes a vision encoder (VL / multimodal image input).
    pub supports_vision: bool,
    /// True if the model checkpoint accepts raw audio waveform / mel-spectrogram inputs natively.
    pub supports_audio: bool,
    /// True if the model checkpoint accepts multi-frame video / temporal tubelet inputs natively.
    pub supports_video: bool,
    /// True if the model checkpoint natively generates audio / speech output (`LFM3-Omni`, `Qwen3-TTS`).
    #[serde(default)]
    pub supports_audio_out: bool,
    /// True if the model checkpoint natively generates image output (`SenseNova-U1.6-8B-MoT` / `neo_chat`).
    #[serde(default)]
    pub supports_image_out: bool,
    /// True if the model checkpoint supports `<think>...</think>` chain-of-thought reasoning.
    pub supports_thinking: bool,
    /// True if the model checkpoint supports structured tool / function calling.
    pub supports_tools: bool,
}

impl Default for ModelModalityCapabilities {
    fn default() -> Self {
        Self {
            supports_vision: false,
            supports_audio: false,
            supports_video: false,
            supports_audio_out: false,
            supports_image_out: false,
            supports_thinking: true,
            supports_tools: true,
        }
    }
}

impl From<&ProcessorConfig> for ModelModalityCapabilities {
    fn from(cfg: &ProcessorConfig) -> Self {
        let supports_video = matches!(
            cfg.kind,
            flm_tokenizer::processor::MediaProcessorKind::Qwen2Vl
                | flm_tokenizer::processor::MediaProcessorKind::Gemma3
        );
        Self {
            supports_vision: cfg.supports_vision(),
            supports_audio: cfg.supports_audio(),
            supports_video,
            supports_audio_out: false,
            supports_image_out: false,
            supports_thinking: true,
            supports_tools: true,
        }
    }
}

impl From<ProcessorConfig> for ModelModalityCapabilities {
    fn from(cfg: ProcessorConfig) -> Self {
        Self::from(&cfg)
    }
}

impl ModelModalityCapabilities {
    /// Constructs capability flags directly from a typed [`ProcessorConfig`].
    #[must_use]
    pub fn from_processor_config(cfg: &ProcessorConfig) -> Self {
        Self::from(cfg)
    }

    /// Returns true if the model supports vision, audio, video input or native audio/image output.
    #[must_use]
    pub const fn is_multimodal(&self) -> bool {
        self.supports_vision
            || self.supports_audio
            || self.supports_video
            || self.supports_audio_out
            || self.supports_image_out
    }

    /// Returns true if the model is an Omni model supporting both vision and audio.
    #[must_use]
    pub const fn is_omni(&self) -> bool {
        self.supports_vision && self.supports_audio
    }

    /// Apply typed `config.json` sub-config presence flags onto capability flags.
    pub const fn apply_config_presence(&mut self, presence: ConfigModalityPresence) {
        if presence.has_vision_config {
            self.supports_vision = true;
        }
        if presence.has_audio_config || presence.has_audio_encoder_config {
            self.supports_audio = true;
        }
        if presence.has_talker_config {
            self.supports_audio_out = true;
        }
        if presence.has_image_out_config {
            self.supports_image_out = true;
        }
    }

    /// Derives capability flags from a `config.json` (or `preprocessor_config.json`) payload,
    /// parsing through typed [`ProcessorConfig`] and typed config keys without heuristic substring matching.
    #[must_use]
    pub fn from_config_json(config_json: &str, fallback_id: &str, fallback_desc: &str) -> Self {
        let probe = match serde_json::from_str::<RawModelConfigModalityProbe>(config_json) {
            Ok(header) => Some(header),
            Err(err) => {
                tracing::trace!("config modality probe parse fallback for {fallback_id}: {err}");
                None
            }
        };
        let apply_probe = |caps: &mut Self| {
            let Some(ref p) = probe else {
                return;
            };
            if p.architectures
                .iter()
                .any(|arch| VIDEO_CAPABLE_ARCHITECTURES.contains(&arch.as_str()))
            {
                caps.supports_video = true;
            }
            caps.apply_config_presence(ConfigModalityPresence {
                has_vision_config: p.vision_config.is_some(),
                has_audio_config: p.audio_config.is_some(),
                has_audio_encoder_config: p.audio_encoder_config.is_some(),
                has_talker_config: p.talker_config.is_some(),
                has_image_out_config: p.fm_modules.is_some()
                    || p.fm_head_dim.is_some_and(|v| v > 0)
                    || p.base_image_seq_len.is_some_and(|v| v > 0)
                    || p.use_pixel_head == Some(true),
            });
            let archs_opt = (!p.architectures.is_empty()).then_some(p.architectures.as_slice());
            caps.apply_architecture_and_model_type_caps(archs_opt, p.model_type.as_deref());
            if caps.is_omni() {
                caps.supports_video = true;
            }
        };
        match ProcessorConfig::from_config_json(config_json) {
            Ok(proc_cfg) => {
                let mut caps = Self::from(&proc_cfg);
                apply_probe(&mut caps);
                return caps;
            }
            Err(err) => {
                tracing::trace!("model config processor fallback for {fallback_id}: {err}");
            }
        }
        match ProcessorConfig::from_preprocessor_json(config_json) {
            Ok(proc_cfg) => {
                let mut caps = Self::from(&proc_cfg);
                apply_probe(&mut caps);
                return caps;
            }
            Err(err) => {
                tracing::trace!("preprocessor config fallback for {fallback_id}: {err}");
            }
        }

        // Exact known alias matching + typed config.json keys (no substring heuristics).
        let mut caps = Self::from_metadata(fallback_id, fallback_desc);
        apply_probe(&mut caps);
        caps
    }

    /// Resolves capabilities from structured Hugging Face `/api/models` metadata (`pipeline_tag`,
    /// `config.architectures`, `config.model_type`, and structured pipeline tags) without
    /// substring false positives on repository names (`L115.A.1`).
    #[must_use]
    pub fn from_hub_wire(
        pipeline_tag: Option<&str>,
        tags: &[String],
        architectures: Option<&[String]>,
        model_type: Option<&str>,
        repo_id: &str,
    ) -> Self {
        let mut caps = Self::from_metadata(repo_id, "");
        if let Some(pipe) = pipeline_tag.map(str::trim) {
            match pipe {
                "image-text-to-text" | "visual-question-answering" | "image-to-text" => {
                    caps.supports_vision = true;
                }
                "audio-text-to-text" | "automatic-speech-recognition" | "audio-classification" => {
                    caps.supports_audio = true;
                }
                "video-text-to-text" | "video" => {
                    caps.supports_vision = true;
                    caps.supports_video = true;
                }
                "text-to-speech" | "text-to-audio" => {
                    caps.supports_audio_out = true;
                }
                "text-to-image" | "image-to-image" => {
                    caps.supports_image_out = true;
                }
                "any-to-any" => {
                    caps.supports_vision = true;
                    caps.supports_audio = true;
                    caps.supports_video = true;
                    caps.supports_audio_out = true;
                }
                _ => {}
            }
        }
        for tag in tags {
            match tag.trim().to_ascii_lowercase().as_str() {
                "image-text-to-text"
                | "vision"
                | "vision-language-model"
                | "vlm"
                | "multimodal"
                | "image-text" => caps.supports_vision = true,
                "audio-text-to-text"
                | "audio"
                | "audio-language-model"
                | "automatic-speech-recognition"
                | "whisper" => {
                    caps.supports_audio = true;
                }
                "video-text-to-text" | "video" | "video-language-model" => {
                    caps.supports_vision = true;
                    caps.supports_video = true;
                }
                "text-to-speech" | "text-to-audio" | "tts" | "audio-out" | "audio_out" => {
                    caps.supports_audio_out = true;
                }
                "text-to-image" | "image-to-image" | "image-generation" | "image-out"
                | "image_out" => {
                    caps.supports_image_out = true;
                }
                "any-to-any" | "omni" => {
                    caps.supports_vision = true;
                    caps.supports_audio = true;
                    caps.supports_video = true;
                    caps.supports_audio_out = true;
                }
                _ => {}
            }
        }
        caps.apply_architecture_and_model_type_caps(architectures, model_type);
        caps
    }

    fn apply_architecture_and_model_type_caps(
        &mut self,
        architectures: Option<&[String]>,
        model_type: Option<&str>,
    ) {
        if let Some(archs) = architectures {
            for arch in archs {
                match arch.as_str() {
                    "Qwen2VLForConditionalGeneration"
                    | "Qwen2_5_VLForConditionalGeneration"
                    | "Qwen3VLForConditionalGeneration"
                    | "Qwen3VLMoeForConditionalGeneration"
                    | "Qwen3_5ForConditionalGeneration"
                    | "Qwen3_5MoeForConditionalGeneration"
                    | "Qwen4ExpForConditionalGeneration"
                    | "Qwen4MoeForConditionalGeneration"
                    | "Gemma3ForConditionalGeneration"
                    | "Gemma4ForConditionalGeneration"
                    | "Gemma4UnifiedForConditionalGeneration"
                    | "LlavaNextVideoForConditionalGeneration" => {
                        self.supports_vision = true;
                        self.supports_video = true;
                    }
                    "PixtralForConditionalGeneration"
                    | "LlavaForConditionalGeneration"
                    | "LlavaNextForConditionalGeneration"
                    | "Idefics3ForConditionalGeneration"
                    | "SmolVLMForConditionalGeneration"
                    | "MllamaForConditionalGeneration"
                    | "Llama4ForConditionalGeneration"
                    | "Inkling2LoopForConditionalGeneration"
                    | "GraniteDoclingForConditionalGeneration"
                    | "UnlimitedSVGForCausalLM"
                    | "DeepseekOCRForCausalLM" => {
                        self.supports_vision = true;
                    }
                    "WhisperForConditionalGeneration"
                    | "Qwen2AudioForConditionalGeneration"
                    | "Gemma3nForConditionalGeneration"
                    | "UltravoxModel" => {
                        self.supports_audio = true;
                    }
                    "Qwen3TtsForConditionalGeneration" | "Qwen3TTSForConditionalGeneration" => {
                        self.supports_audio_out = true;
                    }
                    "Lfm3AudioForConditionalGeneration" | "Lfm3AudioForCausalLM" => {
                        self.supports_audio = true;
                        self.supports_audio_out = true;
                    }
                    "Lfm3OmniForConditionalGeneration" | "D1Model" => {
                        self.supports_vision = true;
                        self.supports_audio = true;
                        self.supports_audio_out = true;
                    }
                    "NEOChatModel"
                    | "NeoChatForConditionalGeneration"
                    | "SenseNovaU16MotForConditionalGeneration" => {
                        self.supports_vision = true;
                        self.supports_image_out = true;
                    }
                    "Qwen2_5OmniForConditionalGeneration" | "Qwen2_5OmniModel" => {
                        self.supports_vision = true;
                        self.supports_audio = true;
                        self.supports_video = true;
                        self.supports_audio_out = true;
                    }
                    _ => {}
                }
            }
        }
        if let Some(mt) = model_type.map(str::trim) {
            match mt {
                "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "qwen3_5" | "qwen3_5_moe"
                | "qwen4_exp" | "gemma3" | "gemma4" | "gemma4_unified" | "llava_next_video" => {
                    self.supports_vision = true;
                    self.supports_video = true;
                }
                "pixtral" | "llava" | "llava_next" | "idefics3" | "smolvlm" | "mllama"
                | "inkling2_loop" | "granite_docling" | "deepseek_vl_v2" => {
                    self.supports_vision = true;
                }
                "whisper" | "qwen2_audio" | "ultravox" => {
                    self.supports_audio = true;
                }
                "qwen3_tts" => {
                    self.supports_audio_out = true;
                }
                "lfm3_audio" => {
                    self.supports_audio = true;
                    self.supports_audio_out = true;
                }
                "lfm3_omni" => {
                    self.supports_vision = true;
                    self.supports_audio = true;
                    self.supports_audio_out = true;
                }
                "neo_chat" => {
                    self.supports_vision = true;
                    self.supports_image_out = true;
                }
                "qwen2_5_omni" => {
                    self.supports_vision = true;
                    self.supports_audio = true;
                    self.supports_video = true;
                    self.supports_audio_out = true;
                }
                _ => {}
            }
        }
    }

    /// Resolves capabilities from known exact repository identifiers.
    ///
    /// NOTE: All heuristic substring checks (such as `"vl"`, `"35b"`, `"omni"`, etc.)
    /// have been removed per L68.B.2. Capabilities must derive from typed processor configs.
    #[must_use]
    pub fn from_metadata(model_id: &str, _description: &str) -> Self {
        let trimmed_id = model_id.trim();
        let is_known_35b_preview = trimmed_id.eq_ignore_ascii_case(ALIAS_REPO_35B)
            || trimmed_id.eq_ignore_ascii_case(SHORT_ALIAS_35B)
            || trimmed_id.eq_ignore_ascii_case(SHORT_ALIAS_32B);

        Self {
            supports_vision: is_known_35b_preview,
            supports_audio: is_known_35b_preview,
            supports_video: is_known_35b_preview,
            supports_audio_out: false,
            supports_image_out: false,
            supports_thinking: true,
            supports_tools: true,
        }
    }
}

/// Multi-tag modality filter for Hugging Face Hub `/api/models` discovery (`L115.A.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubModalityFilter {
    /// All models regardless of modality.
    #[default]
    All,
    /// Any multimodal model (`image-text-to-text`, `audio-text-to-text`, `video-text-to-text`, `any-to-any`).
    MultimodalAny,
    /// Vision-language models (`pipeline_tag=image-text-to-text` / `supports_vision == true`).
    Vision,
    /// Audio-language / speech models (`pipeline_tag=audio-text-to-text` / `supports_audio == true`).
    Audio,
    /// Video-language models (`pipeline_tag=video-text-to-text` / `supports_video == true`).
    Video,
    /// Omni models supporting both vision and audio (`pipeline_tag=any-to-any` / `supports_vision && supports_audio`).
    Omni,
    /// Text-only models (`!is_multimodal()`).
    TextOnly,
    /// Reasoning / `<think>` capable models (`supports_thinking == true`).
    Reasoning,
    /// Tool / function-calling capable models (`supports_tools == true`).
    Tools,
}

impl HubModalityFilter {
    /// All 4 Hugging Face Hub multimodal `pipeline_tag` values fanned out by [`Self::MultimodalAny`].
    pub const MULTIMODAL_PIPELINE_TAGS: [&'static str; 4] = [
        "image-text-to-text",
        "audio-text-to-text",
        "video-text-to-text",
        "any-to-any",
    ];

    /// Parses a CLI or UI modality filter string (`L115.A.1`).
    ///
    /// # Errors
    /// Returns [`crate::error::HubError::InvalidSearchFilter`] if `s` is unrecognized.
    pub fn from_cli_str(s: &str) -> crate::error::Result<Self> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "all" | "*" | "" => Ok(Self::All),
            "multimodal" | "multimodal_any" | "mm" => Ok(Self::MultimodalAny),
            "vision" | "image" | "vl" | "image-text-to-text" => Ok(Self::Vision),
            "audio" | "speech" | "asr" | "audio-text-to-text" => Ok(Self::Audio),
            "video" | "video-text-to-text" => Ok(Self::Video),
            "omni" | "any-to-any" | "any_to_any" => Ok(Self::Omni),
            "text" | "text_only" | "text-only" => Ok(Self::TextOnly),
            "reasoning" | "thinking" | "think" => Ok(Self::Reasoning),
            "tools" | "tool" | "function_calling" => Ok(Self::Tools),
            _ => Err(crate::error::HubError::InvalidSearchFilter {
                filter: "modality filter",
                input: s.to_owned(),
                reason: "expected all, multimodal, vision, audio, video, omni, text-only, reasoning, or tools",
            }),
        }
    }

    /// Returns the primary Hugging Face `/api/models?pipeline_tag=...` parameter when single-pipeline.
    #[must_use]
    pub const fn primary_pipeline_tag(&self) -> Option<&'static str> {
        match self {
            Self::Vision => Some("image-text-to-text"),
            Self::Audio => Some("audio-text-to-text"),
            Self::Video => Some("video-text-to-text"),
            Self::Omni => Some("any-to-any"),
            Self::TextOnly => Some("text-generation"),
            Self::All | Self::MultimodalAny | Self::Reasoning | Self::Tools => None,
        }
    }

    /// Returns an optional `&filter=` tag for `/api/models`.
    #[must_use]
    pub const fn extra_filter_tag(&self) -> Option<&'static str> {
        match self {
            Self::Vision => Some("vision"),
            Self::Audio => Some("audio"),
            Self::All
            | Self::MultimodalAny
            | Self::Video
            | Self::Omni
            | Self::TextOnly
            | Self::Reasoning
            | Self::Tools => None,
        }
    }

    /// Evaluates whether a model's [`ModelModalityCapabilities`] satisfies this filter.
    #[must_use]
    pub const fn matches(&self, caps: &ModelModalityCapabilities) -> bool {
        match self {
            Self::All => true,
            Self::MultimodalAny => caps.is_multimodal(),
            Self::Vision => caps.supports_vision,
            Self::Audio => caps.supports_audio,
            Self::Video => caps.supports_video,
            Self::Omni => caps.supports_vision && caps.supports_audio,
            Self::TextOnly => !caps.is_multimodal(),
            Self::Reasoning => caps.supports_thinking,
            Self::Tools => caps.supports_tools,
        }
    }
}

pub use crate::sizing::{
    DeviceFitSummary, HardwareFitProfile, STRATA_PACK_RESIDENT_MB, is_strata_pack_metadata,
};

#[cfg(test)]
mod tests {
    use flm_tokenizer::processor::{MediaProcessorKind, ProcessorConfig};

    use super::*;

    #[test]
    fn test_substring_heuristics_deleted_from_metadata() {
        // Models that used to falsely match substring heuristics "35b", "vl", "omni", "multimodal"
        let false_positives = [
            "deepseek-ai/deepseek-vl-7b-chat",
            "qwen/qwen2.5-coder-35b-instruct",
            "my-custom-model-35b",
            "vllm-compatible-llama",
            "omnistack-inference-engine",
            "multimodal-concept-paper-text-only",
        ];

        for id in false_positives {
            let caps = ModelModalityCapabilities::from_metadata(id, "A text model description");
            assert!(
                !caps.supports_vision,
                "model '{id}' must not trigger supports_vision from substring"
            );
            assert!(
                !caps.supports_audio,
                "model '{id}' must not trigger supports_audio from substring"
            );
            assert!(!caps.is_multimodal());
        }
    }

    #[test]
    fn test_exact_alias_35b_retains_multimodal_capabilities() {
        let caps = ModelModalityCapabilities::from_metadata("Edge0/Edge0-35B-A3B-preview", "");
        assert!(caps.supports_vision);
        assert!(caps.supports_audio);
        assert!(caps.is_multimodal());

        let caps_short = ModelModalityCapabilities::from_metadata("edge0-35b", "");
        assert!(caps_short.supports_vision);
        assert!(caps_short.supports_audio);
    }

    #[test]
    fn test_real_config_json_fixtures_per_family() {
        let fixtures = [
            (
                r#"{"architectures": ["Qwen2VLForConditionalGeneration"], "vision_config": {"patch_size": 14}}"#,
                true,  // vision
                false, // audio
            ),
            (
                r#"{"architectures": ["Qwen2_5_VLForConditionalGeneration"], "vision_config": {"window_size": 112}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["Gemma3ForConditionalGeneration"], "vision_config": {"image_size": 896}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["LlavaForConditionalGeneration"], "vision_config": {"image_size": 336}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["LlavaNextForConditionalGeneration"], "vision_config": {"image_size": 336}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["PixtralForConditionalGeneration"], "vision_config": {"patch_size": 16}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["Idefics3ForConditionalGeneration"], "vision_config": {"image_size": 364}}"#,
                true,
                false,
            ),
            (
                r#"{"architectures": ["WhisperForConditionalGeneration"], "audio_config": {"num_mel_bins": 128}}"#,
                false,
                true,
            ),
            (
                r#"{"architectures": ["Qwen2_5OmniForConditionalGeneration"], "vision_config": {}, "audio_config": {"num_mel_bins": 128}}"#,
                true,
                true,
            ),
            (
                r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}"#,
                false,
                false,
            ),
        ];

        for (json, expect_vision, expect_audio) in fixtures {
            let caps = ModelModalityCapabilities::from_config_json(
                json,
                "generic-org/generic-model-name",
                "Description",
            );
            assert_eq!(
                caps.supports_vision, expect_vision,
                "vision mismatch for config: {json}"
            );
            assert_eq!(
                caps.supports_audio, expect_audio,
                "audio mismatch for config: {json}"
            );
        }
    }

    #[test]
    fn test_derivation_from_processor_config() {
        let qwen_preproc = r#"{"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 14, "merge_size": 2}"#;
        let proc_cfg = match ProcessorConfig::from_preprocessor_json(qwen_preproc) {
            Ok(c) => c,
            Err(err) => panic!("{err:?}"),
        };
        assert_eq!(proc_cfg.kind, MediaProcessorKind::Qwen2Vl);
        let caps = ModelModalityCapabilities::from_processor_config(&proc_cfg);
        assert!(caps.supports_vision);
        assert!(!caps.supports_audio);
        assert!(caps.is_multimodal());

        let wire_caps = ModelModalityCapabilities::from_hub_wire(
            None,
            &[],
            Some(&["LlavaNextVideoForConditionalGeneration".to_owned()]),
            None,
            "llava-hf/LLaVA-NeXT-Video-7B-hf",
        );
        assert!(wire_caps.supports_vision);
        assert!(wire_caps.supports_video);
    }

    #[test]
    fn test_device_fit_summary_does_not_classify_dense_35b_as_streamed_moe() {
        let fit_dense = DeviceFitSummary::estimate(
            Some(35_000_000_000),
            None,
            "CohereForAI/c4ai-command-r-v01-35b",
            &[],
            8_192,
        );
        assert!(
            matches!(fit_dense, DeviceFitSummary::ExceedsBudget { .. }),
            "dense 35B model exceeding RAM budget must be ExceedsBudget, not ClassSStreamedMoe: {fit_dense:?}"
        );

        let fit_moe = DeviceFitSummary::estimate(
            Some(35_000_000_000),
            None,
            "Qwen/Qwen3.5-35B-A3B-Instruct",
            &[],
            8_192,
        );
        assert!(
            matches!(fit_moe, DeviceFitSummary::ClassSStreamedMoe { .. }),
            "35B-A3B MoE model must be ClassSStreamedMoe: {fit_moe:?}"
        );
    }
}
