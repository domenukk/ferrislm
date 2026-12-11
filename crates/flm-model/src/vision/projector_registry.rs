//! Multimodal projector registry and generic composable vision tower specification (`L145.C.1`).
//!
//! Implements `docs/design/llama_cpp_parity_ecosystem.md` §5.1–§5.3:
//! - [`ProjectorKind`]: maps Hugging Face `vision_config.model_type`, `audio_config.model_type`,
//!   and GGUF `clip.projector_type` strings to canonical projector kinds with loud [`Error::Config`]
//!   errors on unknown kinds (no `#[default]` or silent fallback).
//! - [`PatchEmbeddingKind`], [`VisionBlockKind`], and [`VisionMergerKind`]: composable stage enums
//!   describing patch extraction, transformer block topology, and spatial token reduction / projection.
//! - [`VisionTowerSpec`] and [`GenericVisionTower`]: assemble and execute the priority-order vision
//!   towers of §5.3.

use flm_common::{Error, Result};
use flm_ops::kernels::pixel_unshuffle::PixelUnshuffleReduce;

pub use super::generic_tower::{
    DEFAULT_VISION_LN_EPS, GenericVisionMerger, GenericVisionTower, VisionLayerNorm,
};
use super::{
    block::VisionBlock,
    config::{VisionActFn, VisionConfig},
};
use crate::modules::Linear;

/// Default window size (in patches per spatial axis) for windowed `2D-RoPE` `ViT` towers (`Qwen2.5-VL`, `DeepSeek-OCR`).
pub const DEFAULT_WINDOWED_VIT_WINDOW_SIZE: usize = 8;

/// Default number of learned query tokens for Perceiver Resampler / Q-Former vision mergers (`MiniCPM-V`).
pub const DEFAULT_RESAMPLER_NUM_QUERIES: usize = 64;

/// Canonical multimodal projector kind mapping Hugging Face `vision_config.model_type`,
/// `audio_config.model_type`, and GGUF `clip.projector_type` strings (`L145.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProjectorKind {
    /// `Qwen2-VL` (`qwen2_vl` / GGUF `qwen2vl_merger`).
    Qwen2Vl,
    /// `Qwen2.5-VL` (`qwen2_5_vl` / GGUF `qwen2.5vl_merger`).
    Qwen2_5Vl,
    /// `Qwen3-VL` / `Qwen3.5` (`qwen3_vl` / GGUF `qwen3vl_merger`).
    Qwen3Vl,
    /// `SigLIP` / `PaliGemma` (`siglip_vision_model`, `siglip`, `paligemma` / GGUF `siglip`).
    Siglip,
    /// Gemma 3 vision (`gemma3`, `gemma3_vision` / GGUF `gemma3`, `gemma3v`).
    Gemma3,
    /// Gemma 4 vision (`gemma4`, `gemma4v`, `gemma4_vision` / GGUF `gemma4v`).
    Gemma4v,
    /// Pixtral / Ministral 3 (`pixtral` / GGUF `pixtral`).
    Pixtral,
    /// Llama 4 vision (`llama4_vision_model`, `llama4` / GGUF `llama4`).
    Llama4Vision,
    /// `InternVL` 2.5 / 3 (`intern_vit_6b`, `internvl` / GGUF `internvl`).
    InternVit,
    /// `MiniCPM-V` / `MiniCPM-o` (`minicpmv` / GGUF `minicpmv`, `resampler`).
    MiniCpmV,
    /// `Kimi-VL` / `MoonViT` (`moonvit`, `kimi_vl` / GGUF `moonvit`).
    MoonVit,
    /// `GLM-4V` / `GLM-4.6V` (`glm4v` / GGUF `glm4v`, `ldp`, `ldpv2`).
    Glm4v,
    /// Phi-4 Multimodal / Phi-3.5-Vision (`phi4mm`, `phi3_v` / GGUF `phi4mm`, `phi3v`).
    Phi4Multimodal,
    /// `LFM2-VL` (`lfm2_vl`, `lfm2vl` / GGUF `lfm2vl`).
    Lfm2Vl,
    /// `LLaVA-1.5` / `LLaVA-NeXT` CLIP (`clip_vision_model`, `clip`, `llava` / GGUF `mlp`, `mlp_norm`, `linear`).
    LlavaClip,
    /// `SmolVLM` / `Idefics3` (`idefics3`, `smolvlm` / GGUF `idefics3`, `smolvlm`).
    SmolVlm,
    /// `DeepSeek-OCR` / `LightOn-OCR` / `PaddleOCR-VL` / `GOT-OCR2` (`deepseek_vl_v2`, `got_ocr2`, `lighton_ocr`, `paddle_ocr_vl`).
    DeepseekOcr,
    /// `Inkling-2-Mini` vision tower (`inkling2_vision`).
    Inkling2Vision,
    /// `Qwen4-MoE` vision tower (`qwen4_moe_vision`).
    Qwen4MoeVision,
    /// `Gemma-4-Unified` vision tower (`gemma4_unified_vision`).
    Gemma4UnifiedVision,
    /// `Granite-Docling` vision tower (`granite_docling_vision`).
    GraniteDoclingVision,
    /// `LFM3-VL` hybrid conv+attention vision tower (`lfm3_vl_vision`).
    Lfm3VlVision,
    /// Whisper-style audio encoder (`whisper`, `whisper_encoder` / GGUF `whisper`, `qwen2a`).
    WhisperAudio,
    /// Ultravox-style audio encoder (`ultravox`, `ultravox_audio` / GGUF `ultravox`).
    UltravoxAudio,
    /// Voxtral-style conformer audio encoder (`voxtral`, `voxtral_audio`, `conformer` / GGUF `voxtral`).
    VoxtralAudio,
    /// `Qwen2-Audio` encoder (`qwen2_audio`, `qwen2_audio_encoder` / GGUF `qwen2_audio`).
    Qwen2Audio,
    /// `Gemma-4-Unified` audio encoder (`gemma4_unified_audio`).
    Gemma4UnifiedAudio,
    /// `LFM3-Omni` audio encoder (`lfm3_omni_encoder`).
    Lfm3OmniAudio,
    /// `GigaChat-3.5-Omni` audio encoder (`gigachat3_5_omni_audio`).
    GigaChat35OmniAudio,
}

/// All vision [`ProjectorKind`] variants in the normative priority order of `docs/design/llama_cpp_parity_ecosystem.md` §5.3.
pub const VISION_PROJECTOR_KINDS_PRIORITY_ORDER: [ProjectorKind; 17] = [
    ProjectorKind::Qwen2Vl,
    ProjectorKind::Qwen2_5Vl,
    ProjectorKind::Qwen3Vl,
    ProjectorKind::Siglip,
    ProjectorKind::Gemma3,
    ProjectorKind::Gemma4v,
    ProjectorKind::Pixtral,
    ProjectorKind::Llama4Vision,
    ProjectorKind::InternVit,
    ProjectorKind::MiniCpmV,
    ProjectorKind::MoonVit,
    ProjectorKind::Glm4v,
    ProjectorKind::Phi4Multimodal,
    ProjectorKind::Lfm2Vl,
    ProjectorKind::LlavaClip,
    ProjectorKind::SmolVlm,
    ProjectorKind::DeepseekOcr,
];

/// Late-2026 trending multimodal vision [`ProjectorKind`] variants (`Track L207.D`).
pub const TRENDING_VISION_PROJECTOR_KINDS: [ProjectorKind; 5] = [
    ProjectorKind::Inkling2Vision,
    ProjectorKind::Qwen4MoeVision,
    ProjectorKind::Gemma4UnifiedVision,
    ProjectorKind::GraniteDoclingVision,
    ProjectorKind::Lfm3VlVision,
];

/// Complete set of all vision [`ProjectorKind`] variants sorted by priority tier.
pub const ALL_VISION_PROJECTOR_KINDS: [ProjectorKind; 22] = [
    ProjectorKind::Qwen2Vl,
    ProjectorKind::Qwen2_5Vl,
    ProjectorKind::Qwen3Vl,
    ProjectorKind::Inkling2Vision,
    ProjectorKind::Qwen4MoeVision,
    ProjectorKind::Siglip,
    ProjectorKind::Gemma3,
    ProjectorKind::Gemma4v,
    ProjectorKind::Gemma4UnifiedVision,
    ProjectorKind::Pixtral,
    ProjectorKind::Llama4Vision,
    ProjectorKind::InternVit,
    ProjectorKind::GraniteDoclingVision,
    ProjectorKind::MiniCpmV,
    ProjectorKind::MoonVit,
    ProjectorKind::Glm4v,
    ProjectorKind::Phi4Multimodal,
    ProjectorKind::Lfm2Vl,
    ProjectorKind::Lfm3VlVision,
    ProjectorKind::LlavaClip,
    ProjectorKind::SmolVlm,
    ProjectorKind::DeepseekOcr,
];

/// All audio [`ProjectorKind`] variants (`docs/design/llama_cpp_parity_ecosystem.md` §5.4 + `L207.D`).
pub const AUDIO_PROJECTOR_KINDS: [ProjectorKind; 7] = [
    ProjectorKind::WhisperAudio,
    ProjectorKind::UltravoxAudio,
    ProjectorKind::VoxtralAudio,
    ProjectorKind::Qwen2Audio,
    ProjectorKind::Gemma4UnifiedAudio,
    ProjectorKind::Lfm3OmniAudio,
    ProjectorKind::GigaChat35OmniAudio,
];

impl ProjectorKind {
    const fn descriptor(self) -> (&'static str, &'static str, u8, usize) {
        match self {
            Self::Qwen2Vl => ("qwen2_vl", "qwen2vl_merger", 1, 2),
            Self::Qwen2_5Vl => ("qwen2_5_vl", "qwen2.5vl_merger", 1, 2),
            Self::Qwen3Vl => ("qwen3_vl", "qwen3vl_merger", 1, 2),
            Self::Inkling2Vision => ("inkling2_vision", "inkling2_vision", 1, 2),
            Self::Qwen4MoeVision => ("qwen4_moe_vision", "qwen4_moe_vision", 1, 2),
            Self::Siglip => ("siglip", "siglip", 2, 1),
            Self::Gemma3 => ("gemma3", "gemma3", 2, 2),
            Self::Gemma4v => ("gemma4v", "gemma4v", 2, 2),
            Self::Gemma4UnifiedVision => ("gemma4_unified_vision", "gemma4_unified_vision", 2, 2),
            Self::Pixtral => ("pixtral", "pixtral", 3, 1),
            Self::Llama4Vision => ("llama4_vision", "llama4", 4, 2),
            Self::InternVit => ("intern_vit", "internvl", 5, 2),
            Self::GraniteDoclingVision => {
                ("granite_docling_vision", "granite_docling_vision", 5, 2)
            }
            Self::MiniCpmV => ("minicpmv", "minicpmv", 6, 1),
            Self::MoonVit => ("moonvit", "moonvit", 7, 2),
            Self::Glm4v => ("glm4v", "glm4v", 7, 2),
            Self::Phi4Multimodal => ("phi4mm", "phi4mm", 7, 2),
            Self::Lfm2Vl => ("lfm2_vl", "lfm2vl", 7, 2),
            Self::Lfm3VlVision => ("lfm3_vl_vision", "lfm3_vl_vision", 7, 2),
            Self::LlavaClip => ("llava_clip", "mlp", 8, 1),
            Self::SmolVlm => ("smolvlm", "idefics3", 8, 2),
            Self::DeepseekOcr => ("deepseek_ocr", "deepseekocr", 9, 2),
            Self::WhisperAudio => ("whisper_audio", "whisper", 0, 1),
            Self::UltravoxAudio => ("ultravox_audio", "ultravox", 0, 1),
            Self::VoxtralAudio => ("voxtral_audio", "voxtral", 0, 1),
            Self::Qwen2Audio => ("qwen2_audio", "qwen2_audio", 0, 1),
            Self::Gemma4UnifiedAudio => ("gemma4_unified_audio", "gemma4_unified_audio", 0, 1),
            Self::Lfm3OmniAudio => ("lfm3_omni_encoder", "lfm3_omni_encoder", 0, 1),
            Self::GigaChat35OmniAudio => ("gigachat3_5_omni_audio", "gigachat3_5_omni_audio", 0, 1),
        }
    }

    /// Parse a Hugging Face `vision_config.model_type` string into a [`ProjectorKind`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `model_type` is empty or does not match any supported vision projector.
    pub fn from_hf_vision_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen2_vl" | "qwen2_vl_vision" => Ok(Self::Qwen2Vl),
            "qwen2_5_vl" | "qwen2_5_vl_vision" | "qwen2_5_omni" | "qwen2_5_omni_vision" => {
                Ok(Self::Qwen2_5Vl)
            }
            "qwen3_vl" | "qwen3_vl_vision" | "qwen3_vl_moe" | "qwen3_5" | "qwen3_5_moe"
            | "qwen3_5_text" | "qwen3_5_moe_text" => Ok(Self::Qwen3Vl),
            "inkling2_vision" | "inkling2_loop_vision" | "inkling2_vl" => Ok(Self::Inkling2Vision),
            "qwen4_moe_vision" | "qwen4_vision" | "qwen4_vl" | "qwen4_moe" => {
                Ok(Self::Qwen4MoeVision)
            }
            "siglip" | "siglip_vision_model" | "paligemma" => Ok(Self::Siglip),
            "gemma3" | "gemma3_vision" | "gemma3_siglip" => Ok(Self::Gemma3),
            "gemma4" | "gemma4v" | "gemma4_vision" => Ok(Self::Gemma4v),
            "gemma4_unified_vision" | "gemma4_unified" => Ok(Self::Gemma4UnifiedVision),
            "pixtral" | "pixtral_vision" | "pixtral_vision_model" | "ministral3" => {
                Ok(Self::Pixtral)
            }
            "llama4" | "llama4_vision" | "llama4_vision_model" | "mllama" => Ok(Self::Llama4Vision),
            "intern_vit_6b" | "intern_vit" | "internvl" | "internvl_vision" => Ok(Self::InternVit),
            "granite_docling_vision" | "granite_docling" | "granite_vision" => {
                Ok(Self::GraniteDoclingVision)
            }
            "minicpmv" | "minicpm_v" | "minicpmo" | "resampler_minicpmv" => Ok(Self::MiniCpmV),
            "moonvit" | "kimi_vl" | "kimivl" => Ok(Self::MoonVit),
            "glm4v" | "glm4v_vision" | "glm4_6v" | "cogvlm" => Ok(Self::Glm4v),
            "phi4mm" | "phi4_multimodal" | "phi3_v" | "phi3_vision" => Ok(Self::Phi4Multimodal),
            "lfm2_vl" | "lfm2vl" | "lfm2_vision" => Ok(Self::Lfm2Vl),
            "lfm3_vl_vision" | "lfm3_vl" | "lfm3_vision" | "lfm3_omni_vision" => {
                Ok(Self::Lfm3VlVision)
            }
            "clip" | "clip_vision_model" | "llava" | "llava_next" => Ok(Self::LlavaClip),
            "idefics3" | "idefics3_vision" | "smolvlm" | "smolvlm_vision" => Ok(Self::SmolVlm),
            "deepseek_vl_v2" | "deepseek_ocr" | "got_ocr2" | "lighton_ocr" | "paddle_ocr_vl" => {
                Ok(Self::DeepseekOcr)
            }
            _ => Err(Error::Config(format!(
                "Unknown Hugging Face vision_config.model_type: '{model_type}'"
            ))),
        }
    }

    /// Parse a Hugging Face `audio_config.model_type` string into a [`ProjectorKind`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `model_type` is empty or does not match any supported audio projector.
    pub fn from_hf_audio_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "whisper" | "whisper_encoder" => Ok(Self::WhisperAudio),
            "ultravox" | "ultravox_audio" => Ok(Self::UltravoxAudio),
            "voxtral" | "voxtral_audio" | "conformer" => Ok(Self::VoxtralAudio),
            "qwen2_audio" | "qwen2_audio_encoder" | "qwen2_5_omni_audio" => Ok(Self::Qwen2Audio),
            "gemma4_unified_audio" | "gemma4_audio" => Ok(Self::Gemma4UnifiedAudio),
            "lfm3_omni_encoder" | "lfm3_omni_audio" | "lfm3_audio_encoder" => {
                Ok(Self::Lfm3OmniAudio)
            }
            "gigachat3_5_omni_audio" | "gigachat35_omni_audio" | "gigachat_omni_audio" => {
                Ok(Self::GigaChat35OmniAudio)
            }
            _ => Err(Error::Config(format!(
                "Unknown Hugging Face audio_config.model_type: '{model_type}'"
            ))),
        }
    }

    /// Parse a GGUF `clip.projector_type` string into a [`ProjectorKind`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `projector_type` is empty or unknown.
    pub fn from_gguf_projector_type(projector_type: &str) -> Result<Self> {
        match projector_type.trim().to_ascii_lowercase().as_str() {
            "qwen2vl_merger" | "qwen2_vl" => Ok(Self::Qwen2Vl),
            "qwen2.5vl_merger" | "qwen2_5_vl" | "qwen2.5o" => Ok(Self::Qwen2_5Vl),
            "qwen3vl_merger" | "qwen3_vl" | "qwen35" => Ok(Self::Qwen3Vl),
            "inkling2_vision" | "inkling2vl" => Ok(Self::Inkling2Vision),
            "qwen4_moe_vision" | "qwen4vl_merger" | "qwen4_vl" => Ok(Self::Qwen4MoeVision),
            "siglip" | "paligemma" => Ok(Self::Siglip),
            "gemma3" | "gemma3v" => Ok(Self::Gemma3),
            "gemma4v" | "gemma4" => Ok(Self::Gemma4v),
            "gemma4_unified_vision" | "gemma4_unified" => Ok(Self::Gemma4UnifiedVision),
            "pixtral" => Ok(Self::Pixtral),
            "llama4" | "llama4_vision" => Ok(Self::Llama4Vision),
            "internvl" | "mlp_internvl" => Ok(Self::InternVit),
            "granite_docling_vision" | "granite_docling" => Ok(Self::GraniteDoclingVision),
            "minicpmv" | "resampler" => Ok(Self::MiniCpmV),
            "moonvit" | "kimivl" => Ok(Self::MoonVit),
            "glm4v" | "ldp" | "ldpv2" => Ok(Self::Glm4v),
            "phi4mm" | "phi3v" => Ok(Self::Phi4Multimodal),
            "lfm2vl" | "lfm2_vl" => Ok(Self::Lfm2Vl),
            "lfm3_vl_vision" | "lfm3vl" | "lfm3_vl" => Ok(Self::Lfm3VlVision),
            "mlp" | "mlp_norm" | "linear" | "llava" => Ok(Self::LlavaClip),
            "idefics3" | "smolvlm" => Ok(Self::SmolVlm),
            "deepseekocr" | "got_ocr" | "lightonocr" | "paddleocr" => Ok(Self::DeepseekOcr),
            "whisper" | "qwen2a" => Ok(Self::WhisperAudio),
            "ultravox" => Ok(Self::UltravoxAudio),
            "voxtral" => Ok(Self::VoxtralAudio),
            "qwen2_audio" => Ok(Self::Qwen2Audio),
            "gemma4_unified_audio" | "gemma4a" => Ok(Self::Gemma4UnifiedAudio),
            "lfm3_omni_encoder" | "lfm3_omni_audio" | "lfm3a" => Ok(Self::Lfm3OmniAudio),
            "gigachat3_5_omni_audio" | "gigachat35_omni_audio" => Ok(Self::GigaChat35OmniAudio),
            _ => Err(Error::Config(format!(
                "Unknown GGUF clip.projector_type: '{projector_type}'"
            ))),
        }
    }

    /// Resolve a [`ProjectorKind`] from a parsed Hugging Face `config.json` root object.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if no multimodal config is present or the model type is unknown.
    pub fn from_config_json(root: &serde_json::Value) -> Result<Self> {
        if let Some(vision_cfg) = root.get("vision_config") {
            if let Some(s) = vision_cfg
                .get("model_type")
                .and_then(serde_json::Value::as_str)
            {
                return Self::from_hf_vision_model_type(s);
            }
            if let Some(s) = root.get("model_type").and_then(serde_json::Value::as_str) {
                return Self::from_hf_vision_model_type(s);
            }
            return Err(Error::Config(
                "vision_config is present in config.json but model_type is missing".to_owned(),
            ));
        }
        if let Some(audio_cfg) = root.get("audio_config") {
            if let Some(s) = audio_cfg
                .get("model_type")
                .and_then(serde_json::Value::as_str)
            {
                return Self::from_hf_audio_model_type(s);
            }
            return Err(Error::Config(
                "audio_config is present in config.json but model_type is missing".to_owned(),
            ));
        }
        Err(Error::Config(
            "config.json contains neither vision_config nor audio_config".to_owned(),
        ))
    }

    /// Return the canonical identifier string for this [`ProjectorKind`].
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        self.descriptor().0
    }

    /// Return the canonical GGUF `clip.projector_type` string for this [`ProjectorKind`].
    #[must_use]
    pub const fn gguf_projector_type(self) -> &'static str {
        self.descriptor().1
    }

    /// Return `true` if this projector kind is a vision encoder/projector.
    #[must_use]
    pub const fn is_vision(self) -> bool {
        self.descriptor().2 > 0
    }

    /// Return `true` if this projector kind is an audio encoder/projector.
    #[must_use]
    pub const fn is_audio(self) -> bool {
        self.descriptor().2 == 0
    }

    /// Return the ecosystem §5.3 priority tier (`1..=9`) for vision projectors, or `0` for audio projectors.
    #[must_use]
    pub const fn priority_tier(self) -> u8 {
        self.descriptor().2
    }

    /// Return the default spatial merge factor for this [`ProjectorKind`].
    #[must_use]
    pub const fn default_spatial_merge_size(self) -> usize {
        self.descriptor().3
    }

    /// Return all vision [`ProjectorKind`]s in the priority order of ecosystem §5.3.
    #[must_use]
    pub const fn all_vision_kinds_in_priority_order() -> &'static [Self] {
        &VISION_PROJECTOR_KINDS_PRIORITY_ORDER
    }

    /// Return all supported vision [`ProjectorKind`]s including late-2026 trending multimodal families.
    #[must_use]
    pub const fn all_vision_kinds() -> &'static [Self] {
        &ALL_VISION_PROJECTOR_KINDS
    }

    /// Return `true` when this projector uses a hybrid short-convolution + full-attention vision encoder (`LFM3-VL`).
    #[must_use]
    pub const fn uses_hybrid_conv_attention(self) -> bool {
        matches!(self, Self::Lfm3VlVision)
    }
}

/// Patch-extraction stage kind in a [`VisionTowerSpec`] (`docs/design/llama_cpp_parity_ecosystem.md` §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PatchEmbeddingKind {
    /// 2D patch convolution `[in_channels, patch_size, patch_size] -> hidden_size`.
    Conv2d {
        /// Spatial patch size (`H_patch == W_patch`).
        patch_size: usize,
        /// Number of input image channels (`3` for RGB).
        in_channels: usize,
    },
    /// 3D spatiotemporal patch convolution `[in_channels, temporal_patch_size, patch_size, patch_size] -> hidden_size`.
    Conv3d {
        /// Spatial patch size (`H_patch == W_patch`).
        patch_size: usize,
        /// Temporal patch depth (`2` for Qwen-VL, `1` for single-frame).
        temporal_patch_size: usize,
        /// Number of input image channels (`3` for RGB).
        in_channels: usize,
    },
    /// Direct linear projection from flattened patch vector of length `patch_dim`.
    LinearPatch {
        /// Flattened patch input dimension.
        patch_dim: usize,
    },
}

impl PatchEmbeddingKind {
    /// Return the flattened input feature dimension per patch.
    #[must_use]
    pub const fn patch_dim(self) -> usize {
        match self {
            Self::Conv2d {
                patch_size,
                in_channels,
            } => in_channels * patch_size * patch_size,
            Self::Conv3d {
                patch_size,
                temporal_patch_size,
                in_channels,
            } => in_channels * temporal_patch_size * patch_size * patch_size,
            Self::LinearPatch { patch_dim } => patch_dim,
        }
    }

    /// Return the spatial patch size (`1` for unstructured `LinearPatch`).
    #[must_use]
    pub const fn patch_size(self) -> usize {
        match self {
            Self::Conv2d { patch_size, .. } | Self::Conv3d { patch_size, .. } => patch_size,
            Self::LinearPatch { .. } => 1,
        }
    }
}

/// Transformer block topology kind in a [`VisionTowerSpec`] (`docs/design/llama_cpp_parity_ecosystem.md` §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum VisionBlockKind {
    /// Standard `ViT` block with learned 1D/2D positional embeddings and full bi-directional MHA + MLP.
    StandardVit,
    /// `ViT` block with 2D Rotary Position Embeddings (2D `RoPE` / `M-RoPE`) and full bi-directional MHA + MLP.
    Rope2dVit,
    /// `ViT` block with 2D `RoPE` and local `window_size x window_size` windowed attention.
    WindowedRope2dVit {
        /// Spatial window side length in patches.
        window_size: usize,
    },
    /// Llama 4 vision `ViT` block with 2D axial `RoPE` and pre-norm MHA + MLP.
    Llama4VisionVit,
}

impl VisionBlockKind {
    /// Return `true` if this block topology applies 2D Rotary Position Embeddings.
    #[must_use]
    pub const fn uses_2d_rope(self) -> bool {
        matches!(
            self,
            Self::Rope2dVit | Self::WindowedRope2dVit { .. } | Self::Llama4VisionVit
        )
    }
}

/// Spatial token reduction and multimodal projection stage kind in a [`VisionTowerSpec`] (§5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum VisionMergerKind {
    /// 2x2 spatial patch concatenation (`4 * D_v -> 4 * D_v -> D_m`) with 2-layer MLP (`merge_factor = 2`).
    SpatialMerge2x2,
    /// Pixel shuffle / space-to-depth (`scale_factor^2 * D_v -> D_m`) with 2-layer MLP.
    PixelShuffle {
        /// Spatial downsampling factor along each of height and width.
        scale_factor: usize,
    },
    /// 2D spatial average pooling (`kernel_size x kernel_size`) followed by linear projection.
    AvgPool2d {
        /// Pooling kernel size along each spatial axis.
        kernel_size: usize,
    },
    /// Perceiver resampler cross-attending `num_queries` learned query tokens over patch embeddings.
    PerceiverResampler {
        /// Fixed number of visual query tokens emitted by the resampler.
        num_queries: usize,
    },
    /// `Q-Former` bottleneck producing `num_queries` query tokens.
    QFormer {
        /// Fixed number of visual query tokens emitted by the `Q-Former`.
        num_queries: usize,
    },
    /// 2-layer MLP with GELU activation and no spatial reduction (`merge_factor = 1`).
    Mlp2xGelu,
    /// Single linear projection with no spatial reduction (`merge_factor = 1`).
    Linear,
}

impl VisionMergerKind {
    /// Return the spatial merge factor along each spatial dimension (`1` for non-merging or fixed-query mergers).
    #[must_use]
    pub const fn spatial_merge_factor(self) -> usize {
        match self {
            Self::SpatialMerge2x2 => 2,
            Self::PixelShuffle { scale_factor } => scale_factor,
            Self::AvgPool2d { kernel_size } => kernel_size,
            Self::PerceiverResampler { .. }
            | Self::QFormer { .. }
            | Self::Mlp2xGelu
            | Self::Linear => 1,
        }
    }

    /// Return the input feature dimension required by the merger's first projection layer.
    #[must_use]
    pub const fn merged_input_dim(self, hidden_size: usize) -> usize {
        match self {
            Self::SpatialMerge2x2 => hidden_size * 4,
            Self::PixelShuffle { scale_factor } => hidden_size * scale_factor * scale_factor,
            Self::AvgPool2d { .. }
            | Self::PerceiverResampler { .. }
            | Self::QFormer { .. }
            | Self::Mlp2xGelu
            | Self::Linear => hidden_size,
        }
    }

    /// Compute the exact number of visual tokens emitted after the merger stage for a `(grid_h, grid_w)` patch grid.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `grid_h == 0`, `grid_w == 0`, or the grid is not divisible by the merge factor.
    pub fn expected_token_count(self, grid_h: usize, grid_w: usize) -> Result<usize> {
        if grid_h == 0 || grid_w == 0 {
            return Err(Error::InvalidShape(format!(
                "Vision patch grid dimensions must be non-zero, got ({grid_h}, {grid_w})"
            )));
        }
        let num_patches = grid_h * grid_w;
        match self {
            Self::SpatialMerge2x2 => {
                if !grid_h.is_multiple_of(2) || !grid_w.is_multiple_of(2) {
                    return Err(Error::InvalidShape(format!(
                        "SpatialMerge2x2 requires even patch grid dimensions, got ({grid_h}, {grid_w})"
                    )));
                }
                Ok(num_patches.div_euclid(4))
            }
            Self::PixelShuffle { scale_factor }
            | Self::AvgPool2d {
                kernel_size: scale_factor,
            } => {
                if scale_factor == 0
                    || !grid_h.is_multiple_of(scale_factor)
                    || !grid_w.is_multiple_of(scale_factor)
                {
                    return Err(Error::InvalidShape(format!(
                        "{self:?} requires grid ({grid_h}, {grid_w}) divisible by {scale_factor}"
                    )));
                }
                Ok(num_patches.div_euclid(scale_factor * scale_factor))
            }
            Self::PerceiverResampler { num_queries } | Self::QFormer { num_queries } => {
                if num_queries == 0 {
                    return Err(Error::InvalidShape(
                        "Resampler/QFormer num_queries must be > 0".to_owned(),
                    ));
                }
                Ok(num_queries)
            }
            Self::Mlp2xGelu | Self::Linear => Ok(num_patches),
        }
    }
}

/// Composable specification for a vision encoder + multimodal projector tower (`L145.C.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionTowerSpec {
    /// Canonical projector kind.
    pub kind: ProjectorKind,
    /// Vision encoder hyperparameters.
    pub config: VisionConfig,
    /// Patch-embedding stage kind.
    pub patch_embedding: PatchEmbeddingKind,
    /// Transformer block topology kind.
    pub block_kind: VisionBlockKind,
    /// Spatial reduction and multimodal projection stage kind.
    pub merger_kind: VisionMergerKind,
    /// Optional intermediate `ViT` block indices extracted for Qwen3-VL `DeepStack` visual residual injection (`L110.M.1`).
    pub deepstack_visual_indexes: Vec<usize>,
}

fn json_usize(obj: &serde_json::Value, key: &str) -> Result<Option<usize>> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let u = val.as_u64().ok_or_else(|| {
        Error::Config(format!(
            "vision_config.{key} must be a non-negative integer, got {val}"
        ))
    })?;
    usize::try_from(u)
        .map(Some)
        .map_err(|e| Error::Config(format!("vision_config.{key} overflow: {e}")))
}

fn require_json_usize(obj: &serde_json::Value, key: &str) -> Result<usize> {
    json_usize(obj, key)?
        .ok_or_else(|| Error::Config(format!("Missing required vision_config key '{key}'")))
}

impl VisionTowerSpec {
    /// Assemble a [`VisionTowerSpec`] from a [`ProjectorKind`] and [`VisionConfig`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `kind` is an audio projector or if [`VisionConfig`] has zero dimensions.
    pub fn from_kind_and_config(kind: ProjectorKind, mut config: VisionConfig) -> Result<Self> {
        if !kind.is_vision() || kind.priority_tier() == 0 {
            return Err(Error::Config(format!(
                "ProjectorKind '{}' (gguf='{}') is an audio projector, not a vision tower",
                kind.canonical_name(),
                kind.gguf_projector_type()
            )));
        }
        if config.patch_size == 0
            || config.hidden_size == 0
            || config.num_hidden_layers == 0
            || config.num_attention_heads == 0
            || config.out_hidden_size == 0
            || !config
                .hidden_size
                .is_multiple_of(config.num_attention_heads)
        {
            return Err(Error::Config(format!(
                "Invalid VisionConfig dimensions for '{}': {config:?}",
                kind.canonical_name()
            )));
        }
        config.head_dim = config.hidden_size.div_euclid(config.num_attention_heads);

        let uses_conv3d = matches!(
            kind,
            ProjectorKind::Qwen2Vl
                | ProjectorKind::Qwen2_5Vl
                | ProjectorKind::Qwen3Vl
                | ProjectorKind::Inkling2Vision
                | ProjectorKind::Qwen4MoeVision
        );
        if !uses_conv3d {
            config.temporal_patch_size = 1;
        }
        let patch_embedding = if uses_conv3d {
            PatchEmbeddingKind::Conv3d {
                patch_size: config.patch_size,
                temporal_patch_size: config.temporal_patch_size.max(1),
                in_channels: config.in_channels,
            }
        } else {
            PatchEmbeddingKind::Conv2d {
                patch_size: config.patch_size,
                in_channels: config.in_channels,
            }
        };

        let block_kind = match kind {
            ProjectorKind::Qwen2_5Vl | ProjectorKind::DeepseekOcr => {
                VisionBlockKind::WindowedRope2dVit {
                    window_size: DEFAULT_WINDOWED_VIT_WINDOW_SIZE,
                }
            }
            ProjectorKind::Qwen2Vl
            | ProjectorKind::Qwen3Vl
            | ProjectorKind::Qwen4MoeVision
            | ProjectorKind::Pixtral
            | ProjectorKind::MoonVit
            | ProjectorKind::Glm4v
            | ProjectorKind::Lfm2Vl
            | ProjectorKind::Lfm3VlVision => VisionBlockKind::Rope2dVit,
            ProjectorKind::Llama4Vision => VisionBlockKind::Llama4VisionVit,
            _ => VisionBlockKind::StandardVit,
        };

        let scale = config.spatial_merge_size.max(2);
        let (merger_kind, norm_merge, merger_reduce) = match kind {
            ProjectorKind::Qwen2Vl
            | ProjectorKind::Qwen2_5Vl
            | ProjectorKind::Qwen3Vl
            | ProjectorKind::Inkling2Vision
            | ProjectorKind::Qwen4MoeVision => (
                if scale == 2 {
                    VisionMergerKind::SpatialMerge2x2
                } else {
                    VisionMergerKind::PixelShuffle {
                        scale_factor: scale,
                    }
                },
                scale,
                PixelUnshuffleReduce::None,
            ),
            ProjectorKind::MoonVit | ProjectorKind::Glm4v | ProjectorKind::DeepseekOcr => (
                VisionMergerKind::SpatialMerge2x2,
                2,
                PixelUnshuffleReduce::None,
            ),
            ProjectorKind::Gemma3 | ProjectorKind::Gemma4v | ProjectorKind::Gemma4UnifiedVision => {
                (
                    VisionMergerKind::AvgPool2d { kernel_size: scale },
                    scale,
                    PixelUnshuffleReduce::Mean,
                )
            }
            ProjectorKind::Llama4Vision
            | ProjectorKind::InternVit
            | ProjectorKind::GraniteDoclingVision
            | ProjectorKind::Phi4Multimodal
            | ProjectorKind::Lfm2Vl
            | ProjectorKind::Lfm3VlVision
            | ProjectorKind::SmolVlm => (
                VisionMergerKind::PixelShuffle {
                    scale_factor: scale,
                },
                scale,
                PixelUnshuffleReduce::None,
            ),
            ProjectorKind::MiniCpmV => (
                VisionMergerKind::PerceiverResampler {
                    num_queries: DEFAULT_RESAMPLER_NUM_QUERIES,
                },
                1,
                PixelUnshuffleReduce::None,
            ),
            ProjectorKind::Pixtral | ProjectorKind::LlavaClip => {
                (VisionMergerKind::Mlp2xGelu, 1, PixelUnshuffleReduce::None)
            }
            ProjectorKind::Siglip => (VisionMergerKind::Linear, 1, PixelUnshuffleReduce::None),
            ProjectorKind::WhisperAudio
            | ProjectorKind::UltravoxAudio
            | ProjectorKind::VoxtralAudio
            | ProjectorKind::Qwen2Audio
            | ProjectorKind::Gemma4UnifiedAudio
            | ProjectorKind::Lfm3OmniAudio
            | ProjectorKind::GigaChat35OmniAudio => {
                return Err(Error::Config(format!(
                    "Audio projector '{}' cannot build a VisionTowerSpec",
                    kind.canonical_name()
                )));
            }
        };
        config.spatial_merge_size = norm_merge;
        config.merger_reduce = merger_reduce;
        if let VisionBlockKind::WindowedRope2dVit { window_size } = block_kind
            && config.window_size.is_none()
        {
            config.window_size = Some(window_size);
        }

        Ok(Self {
            kind,
            config,
            patch_embedding,
            block_kind,
            merger_kind,
            deepstack_visual_indexes: Vec::new(),
        })
    }

    /// Parse a [`VisionTowerSpec`] directly from a Hugging Face `config.json` root value.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `vision_config` is missing, `model_type` is unknown, or dimensions are invalid.
    pub fn from_config_json(root: &serde_json::Value) -> Result<Self> {
        let kind = ProjectorKind::from_config_json(root)?;
        let deepstack_visual_indexes = crate::arch::qwen::extract_deepstack_visual_indexes(root);
        let vision_val = root.get("vision_config").ok_or_else(|| {
            Error::Config("Missing 'vision_config' object in config.json".to_owned())
        })?;
        let patch_size = match json_usize(vision_val, "patch_size")? {
            Some(v) => v,
            None => require_json_usize(vision_val, "native_patch_size")?,
        };
        let hidden_size = require_json_usize(vision_val, "hidden_size")?;
        let intermediate_size = match json_usize(vision_val, "intermediate_size")? {
            Some(v) => v,
            None => require_json_usize(vision_val, "projection_hidden_dim")?,
        };
        let num_hidden_layers = require_json_usize(vision_val, "num_hidden_layers")?;
        let num_attention_heads = require_json_usize(vision_val, "num_attention_heads")?;
        let in_channels = json_usize(vision_val, "in_channels")?.unwrap_or(3);
        let temporal_patch_size = json_usize(vision_val, "temporal_patch_size")?.unwrap_or(1);
        let spatial_merge_size = match json_usize(vision_val, "spatial_merge_size")? {
            Some(v) => v,
            None => json_usize(vision_val, "adapter_merge_size")?
                .unwrap_or_else(|| kind.default_spatial_merge_size()),
        };
        let window_size = json_usize(vision_val, "window_size")?;

        let text_hidden_u64 = root
            .get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                root.get("text_config")
                    .and_then(|t| t.get("hidden_size"))
                    .and_then(serde_json::Value::as_u64)
            });
        let text_hidden = match text_hidden_u64 {
            Some(u) => Some(
                usize::try_from(u)
                    .map_err(|e| Error::Config(format!("hidden_size overflow: {e}")))?,
            ),
            None => None,
        };
        let out_hidden_size = json_usize(vision_val, "out_hidden_size")?
            .or(json_usize(vision_val, "text_hidden_size")?)
            .or(text_hidden)
            .unwrap_or(hidden_size);

        let act_fn = match vision_val
            .get("hidden_act")
            .or_else(|| vision_val.get("act_fn"))
            .and_then(serde_json::Value::as_str)
        {
            Some("silu") => VisionActFn::Silu,
            Some("swiglu") => VisionActFn::Swiglu,
            Some("gelu_pytorch_tanh" | "gelu_new" | "gelu_fast") => VisionActFn::GeluTanh,
            _ => VisionActFn::GeluErf,
        };
        let head_dim = match hidden_size.checked_div(num_attention_heads).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let cfg = VisionConfig {
            patch_size,
            spatial_merge_size,
            temporal_patch_size,
            in_channels,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            window_size,
            act_fn,
            merger_reduce: PixelUnshuffleReduce::None,
            out_hidden_size,
        };
        let mut spec = Self::from_kind_and_config(kind, cfg)?;
        spec.deepstack_visual_indexes = deepstack_visual_indexes;
        Ok(spec)
    }

    /// Return the expected output visual token count after the merger stage for a `(grid_h, grid_w)` patch grid.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `(grid_h, grid_w)` is incompatible with [`Self::merger_kind`].
    pub fn expected_token_count(&self, grid_h: usize, grid_w: usize) -> Result<usize> {
        self.merger_kind.expected_token_count(grid_h, grid_w)
    }

    /// Return the spatial merge factor along each spatial dimension.
    #[must_use]
    pub const fn spatial_merge_factor(&self) -> usize {
        self.merger_kind.spatial_merge_factor()
    }

    /// Build a deterministic [`GenericVisionTower`] populated with synthetic weights seeded by `seed`.
    ///
    /// # Errors
    /// Returns [`Error`] if tensor validation fails.
    pub fn build_deterministic_tower(&self, seed: u64) -> Result<GenericVisionTower> {
        let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let raw_u16 = ((rng_state >> 32) & 0xFFFF) as u16;
            ((f32::from(raw_u16) / 65535.0) - 0.5) * 0.05
        };
        let make_linear =
            |in_dim: usize, out_dim: usize, rng_fn: &mut dyn FnMut() -> f32| -> Linear {
                let w: Vec<f32> = std::iter::repeat_with(&mut *rng_fn)
                    .take(out_dim * in_dim)
                    .collect();
                let b: Vec<f32> = std::iter::repeat_with(|| rng_fn() * 0.1)
                    .take(out_dim)
                    .collect();
                Linear::new(in_dim, out_dim, w, Some(b))
            };
        let make_ln = |dim: usize| -> Result<VisionLayerNorm> {
            VisionLayerNorm::new(
                vec![1.0_f32; dim],
                Some(vec![0.0_f32; dim]),
                DEFAULT_VISION_LN_EPS,
            )
        };

        let (patch_dim, d, inter, out_d) = (
            self.patch_embedding.patch_dim(),
            self.config.hidden_size,
            self.config.intermediate_size,
            self.config.out_hidden_size,
        );
        let patch_proj = make_linear(patch_dim, d, &mut next_f32);
        let pos_embed = (!self.block_kind.uses_2d_rope()).then(|| {
            let max_grid = 16usize;
            std::iter::repeat_with(|| next_f32() * 0.02)
                .take(max_grid * max_grid * d)
                .collect()
        });

        let mut blocks = Vec::with_capacity(self.config.num_hidden_layers);
        for _ in 0..self.config.num_hidden_layers {
            let q_proj = make_linear(d, d, &mut next_f32);
            let k_proj = make_linear(d, d, &mut next_f32);
            let v_proj = make_linear(d, d, &mut next_f32);
            let o_proj = make_linear(d, d, &mut next_f32);
            let fc1 = make_linear(d, inter, &mut next_f32);
            let up = if self.config.act_fn == VisionActFn::Swiglu {
                Some(make_linear(d, inter, &mut next_f32))
            } else {
                None
            };
            let fc2 = make_linear(inter, d, &mut next_f32);
            blocks.push(VisionBlock::new(
                self.config.clone(),
                (vec![1.0_f32; d], vec![1.0_f32; d]),
                (q_proj, k_proj, v_proj, o_proj),
                (fc1, up, fc2),
            ));
        }

        let merger = match self.merger_kind {
            VisionMergerKind::SpatialMerge2x2 | VisionMergerKind::PixelShuffle { .. } => {
                let scale_factor = self.merger_kind.spatial_merge_factor();
                let merged_dim = self.merger_kind.merged_input_dim(d);
                GenericVisionMerger::SpatialMergeMlp {
                    scale_factor,
                    norm: Some(make_ln(merged_dim)?),
                    mlp0: make_linear(merged_dim, out_d, &mut next_f32),
                    act: VisionActFn::GeluErf,
                    mlp2: make_linear(out_d, out_d, &mut next_f32),
                }
            }
            VisionMergerKind::AvgPool2d { kernel_size } => GenericVisionMerger::AvgPoolLinear {
                kernel_size,
                norm: Some(make_ln(d)?),
                proj: make_linear(d, out_d, &mut next_f32),
            },
            VisionMergerKind::PerceiverResampler { num_queries }
            | VisionMergerKind::QFormer { num_queries } => GenericVisionMerger::Resampler {
                queries: std::iter::repeat_with(&mut next_f32)
                    .take(num_queries * d)
                    .collect(),
                num_queries,
                kv_proj: make_linear(d, d, &mut next_f32),
                out_proj: make_linear(d, out_d, &mut next_f32),
                norm: Some(make_ln(out_d)?),
            },
            VisionMergerKind::Mlp2xGelu => GenericVisionMerger::Mlp2x {
                norm: Some(make_ln(d)?),
                fc1: make_linear(d, out_d, &mut next_f32),
                act: VisionActFn::GeluErf,
                fc2: make_linear(out_d, out_d, &mut next_f32),
            },
            VisionMergerKind::Linear => GenericVisionMerger::LinearProj {
                norm: Some(make_ln(d)?),
                proj: make_linear(d, out_d, &mut next_f32),
            },
        };

        GenericVisionTower::new(
            self.clone(),
            patch_proj,
            pos_embed,
            blocks,
            Some(make_ln(d)?),
            merger,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_l207_trending_vision_and_audio_projector_mappings_and_towers() {
        let vision_cases = [
            ("inkling2_vision", ProjectorKind::Inkling2Vision),
            ("qwen4_moe_vision", ProjectorKind::Qwen4MoeVision),
            ("gemma4_unified_vision", ProjectorKind::Gemma4UnifiedVision),
            (
                "granite_docling_vision",
                ProjectorKind::GraniteDoclingVision,
            ),
            ("lfm3_vl_vision", ProjectorKind::Lfm3VlVision),
        ];
        for (raw, expected) in vision_cases {
            let parsed = ProjectorKind::from_hf_vision_model_type(raw).expect("hf vision parse");
            assert_eq!(parsed, expected);
            assert!(parsed.is_vision());
            assert_eq!(
                ProjectorKind::from_gguf_projector_type(parsed.gguf_projector_type())
                    .expect("gguf roundtrip"),
                expected
            );
            let mut cfg = VisionConfig::test_fixture();
            cfg.patch_size = 4;
            cfg.temporal_patch_size = 2;
            cfg.hidden_size = 16;
            cfg.intermediate_size = 32;
            cfg.num_attention_heads = 4;
            cfg.head_dim = 4;
            let spec = VisionTowerSpec::from_kind_and_config(expected, cfg).expect("build spec");
            let tower = spec.build_deterministic_tower(17).expect("build tower");
            let patches = vec![0.1_f32; 16 * spec.patch_embedding.patch_dim()];
            let out = tower.forward_cpu(&patches, 4, 4).expect("forward");
            assert_eq!(out.len(), 4 * spec.config.out_hidden_size);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        assert!(ProjectorKind::Lfm3VlVision.uses_hybrid_conv_attention());
        assert!(!ProjectorKind::Inkling2Vision.uses_hybrid_conv_attention());

        let audio_cases = [
            ("gemma4_unified_audio", ProjectorKind::Gemma4UnifiedAudio),
            ("lfm3_omni_encoder", ProjectorKind::Lfm3OmniAudio),
            ("gigachat3_5_omni_audio", ProjectorKind::GigaChat35OmniAudio),
        ];
        for (raw, expected) in audio_cases {
            let parsed = ProjectorKind::from_hf_audio_model_type(raw).expect("hf audio parse");
            assert_eq!(parsed, expected);
            assert!(parsed.is_audio());
            assert_eq!(
                ProjectorKind::from_gguf_projector_type(parsed.gguf_projector_type())
                    .expect("gguf audio roundtrip"),
                expected
            );
            let audio_spec = crate::vision::AudioTowerSpec::from_projector_kind(expected, 1024)
                .expect("audio tower spec");
            assert_eq!(audio_spec.out_hidden_size, 1024);
        }
    }
}
