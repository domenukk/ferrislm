//! Strongly typed media processor configurations, image geometry, and audio specifications.

use std::num::NonZeroU8;

use serde::{Deserialize, Serialize};

/// Default RGB channel normalization mean (`[R, G, B]`).
pub const DEFAULT_IMAGE_MEAN_RGB: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// Default RGB channel standard deviation (`[R, G, B]`).
pub const DEFAULT_IMAGE_STD_RGB: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
/// Default pixel rescale factor (`1.0 / 255.0`).
pub const DEFAULT_RESCALE_FACTOR: f32 = 1.0 / 255.0;

/// Default patch size value (`14`).
pub const DEFAULT_PATCH_SIZE_VAL: u8 = 14;
/// Default merge size value (`2`).
pub const DEFAULT_MERGE_SIZE_VAL: u8 = 2;
/// Default temporal patch size value (`2`).
pub const DEFAULT_TEMPORAL_PATCH_SIZE_VAL: u8 = 2;
/// Default Pixtral patch size value (`16`).
pub const DEFAULT_PIXTRAL_PATCH_SIZE_VAL: u8 = 16;

/// Default minimum resized pixel area (`56 * 56 = 3,136`).
pub const DEFAULT_MIN_PIXELS: u32 = 56 * 56;
/// Default maximum resized pixel area (`14 * 14 * 4 * 1280 = 1,003,520`).
pub const DEFAULT_MAX_PIXELS: u32 = 14 * 14 * 4 * 1280;

/// Default Gemma-3 crop resolution (`896`).
pub const DEFAULT_GEMMA3_CROP_SIZE: u16 = 896;
/// Default visual tokens emitted per crop in Gemma-3 (`256`).
pub const DEFAULT_GEMMA3_TOKENS_PER_CROP: u16 = 256;
/// Default `LLaVA` image resolution (`336`).
pub const DEFAULT_LLAVA_IMAGE_SIZE: u16 = 336;
/// Default Idefics3 image resolution (`364`).
pub const DEFAULT_IDEFICS3_IMAGE_SIZE: u16 = 364;
/// Default Pixtral maximum image side length (`1024`).
pub const DEFAULT_PIXTRAL_MAX_IMAGE_SIZE: u16 = 1024;

/// Default audio sampling rate in Hz (`16,000`).
pub const DEFAULT_AUDIO_SAMPLING_RATE: u32 = 16_000;
/// Default Mel filterbank bins (`128`).
pub const DEFAULT_AUDIO_MEL_BINS: u16 = 128;
/// Default STFT hop length in samples (`160`).
pub const DEFAULT_AUDIO_HOP_LENGTH: u16 = 160;
/// Default STFT window length in samples (`400`).
pub const DEFAULT_AUDIO_N_FFT: u16 = 400;
/// Default temporal downsampling factor (`2`).
pub const DEFAULT_AUDIO_DOWNSAMPLE_VAL: u8 = 2;

/// Strongly typed multimodal media processor architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MediaProcessorKind {
    /// Qwen2-VL: dynamic smart resize to multiples of 28 within `[min_pixels, max_pixels]`.
    Qwen2Vl,
    /// Qwen2.5-VL: windowed attention vision tower and temporal video patches.
    Qwen25Vl,
    /// Gemma-3: fixed 896x896, `SigLIP` patch 14 pooled to 256 tokens; optional pan-and-scan.
    Gemma3,
    /// `LLaVA`: fixed 336x336 patch grid.
    Llava,
    /// LLaVA-NeXT: anyres dynamic crop grid with image newlines.
    LlavaNext,
    /// Pixtral: variable size, patch 16, `[IMG_BREAK]` per row, `[IMG_END]`.
    Pixtral,
    /// Idefics3: 364x364 tiles with pixel shuffle.
    Idefics3,
    /// Whisper: 16 kHz audio STFT Mel spectrogram feature extractor.
    WhisperAudio,
}

impl MediaProcessorKind {
    /// Returns true if this processor processes visual inputs (images or video).
    #[must_use]
    pub const fn is_vision(&self) -> bool {
        match self {
            Self::Qwen2Vl
            | Self::Qwen25Vl
            | Self::Gemma3
            | Self::Llava
            | Self::LlavaNext
            | Self::Pixtral
            | Self::Idefics3 => true,
            Self::WhisperAudio => false,
        }
    }

    /// Returns true if this processor processes audio inputs.
    #[must_use]
    pub const fn is_audio(&self) -> bool {
        match self {
            Self::WhisperAudio => true,
            Self::Qwen2Vl
            | Self::Qwen25Vl
            | Self::Gemma3
            | Self::Llava
            | Self::LlavaNext
            | Self::Pixtral
            | Self::Idefics3 => false,
        }
    }

    /// Canonical string identifier for this processor kind.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Qwen2Vl => "qwen2_vl",
            Self::Qwen25Vl => "qwen2_5_vl",
            Self::Gemma3 => "gemma3",
            Self::Llava => "llava",
            Self::LlavaNext => "llava_next",
            Self::Pixtral => "pixtral",
            Self::Idefics3 => "idefics3",
            Self::WhisperAudio => "whisper_audio",
        }
    }
}

/// Image resample filter algorithms used during resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResampleFilter {
    /// Bilinear interpolation (PIL mode 2).
    Bilinear,
    /// Bicubic interpolation (PIL mode 3).
    Bicubic,
    /// Nearest neighbour (PIL mode 0).
    Nearest,
    /// Lanczos filtering (PIL mode 1).
    Lanczos,
}

impl ResampleFilter {
    /// String representation of the resample filter.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
            Self::Nearest => "nearest",
            Self::Lanczos => "lanczos",
        }
    }
}

/// Strongly typed configuration for vision preprocessors and feature extractors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageProcessorConfig {
    /// `ViT` patch size in pixels (e.g. 14 or 16).
    pub patch_size: NonZeroU8,
    /// Spatial patch merge factor (e.g. 2 for 2x2 merged tokens).
    pub spatial_merge_size: NonZeroU8,
    /// Temporal patch size in video frames (e.g. 2).
    pub temporal_patch_size: NonZeroU8,
    /// Target image resolution for fixed-size models (e.g. 336 for `LLaVA`, 364 for Idefics3).
    pub image_size: Option<u16>,
    /// Pan-and-scan crop size (e.g. 896 for Gemma-3).
    pub crop_size: Option<u16>,
    /// Longest allowed edge in pixels (e.g. 1024 for Pixtral).
    pub longest_edge: Option<u16>,
    /// Shortest allowed edge in pixels.
    pub shortest_edge: Option<u16>,
    /// Minimum allowed pixel area after resizing.
    pub min_pixels: Option<u32>,
    /// Maximum allowed pixel area after resizing.
    pub max_pixels: Option<u32>,
    /// Windowed attention size in vision tower (e.g. 112 for Qwen2.5-VL).
    pub window_size: Option<u16>,
    /// Number of visual soft tokens emitted per crop view.
    pub tokens_per_crop: Option<u16>,
    /// Whether to generate pan-and-scan crops (Gemma-3).
    pub do_pan_and_scan: bool,
    /// Per-channel RGB normalization mean (`[R, G, B]`).
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization standard deviation (`[R, G, B]`).
    pub image_std: [f32; 3],
    /// Rescale multiplier applied to raw pixel values (typically `1.0 / 255.0`).
    pub rescale_factor: f32,
    /// Interpolation filter used when resizing images.
    pub resample: ResampleFilter,
}

/// Strongly typed configuration for audio preprocessors and Mel feature extractors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioProcessorConfig {
    /// Target audio sample rate in Hz (typically 16,000).
    pub sampling_rate: u32,
    /// Number of Mel frequency bins (typically 80 or 128).
    pub num_mel_bins: u16,
    /// STFT hop length in samples (typically 160 = 10 ms).
    pub hop_length: u16,
    /// FFT window size in samples (typically 400 = 25 ms).
    pub n_fft: u16,
    /// Temporal downsampling ratio in the audio encoder tower (typically 2).
    pub temporal_downsample: NonZeroU8,
}

impl Default for AudioProcessorConfig {
    fn default() -> Self {
        Self {
            sampling_rate: DEFAULT_AUDIO_SAMPLING_RATE,
            num_mel_bins: DEFAULT_AUDIO_MEL_BINS,
            hop_length: DEFAULT_AUDIO_HOP_LENGTH,
            n_fft: DEFAULT_AUDIO_N_FFT,
            temporal_downsample: NonZeroU8::new(DEFAULT_AUDIO_DOWNSAMPLE_VAL)
                .unwrap_or(NonZeroU8::MIN),
        }
    }
}

impl AudioProcessorConfig {
    /// Compute `(mel_frames, num_audio_tokens)` for an audio clip with `num_pcm_samples` samples.
    #[inline]
    #[must_use]
    pub const fn compute_token_count(&self, num_pcm_samples: usize) -> (usize, usize) {
        let hop = if self.hop_length == 0 {
            1
        } else {
            self.hop_length as usize
        };
        let downsample = self.temporal_downsample.get() as usize;
        let n_fft = self.n_fft as usize;
        let mel_frames = if num_pcm_samples <= n_fft {
            1
        } else {
            match (num_pcm_samples - n_fft).checked_div(hop) {
                Some(q) => q + 1,
                None => 1,
            }
        };
        let audio_tokens = mel_frames.div_ceil(downsample);
        (mel_frames, audio_tokens)
    }
}

/// Unified media processor configuration parsed from preprocessor and model JSONs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessorConfig {
    /// Detected media processor architecture family.
    pub kind: MediaProcessorKind,
    /// Optional image processor configuration.
    pub image: Option<ImageProcessorConfig>,
    /// Optional audio processor configuration.
    pub audio: Option<AudioProcessorConfig>,
}

impl ProcessorConfig {
    /// Returns the detected media processor architecture family.
    #[must_use]
    pub const fn kind(&self) -> MediaProcessorKind {
        self.kind
    }

    /// Returns true if this configuration supports visual inputs.
    #[must_use]
    pub const fn supports_vision(&self) -> bool {
        self.image.is_some() || self.kind.is_vision()
    }

    /// Returns true if this configuration supports audio inputs.
    #[must_use]
    pub const fn supports_audio(&self) -> bool {
        self.audio.is_some() || self.kind.is_audio()
    }

    /// Returns true if this configuration supports either vision or audio.
    #[must_use]
    pub const fn is_multimodal(&self) -> bool {
        self.supports_vision() || self.supports_audio()
    }

    /// Optional reference to the image processor configuration.
    #[must_use]
    pub const fn image(&self) -> Option<&ImageProcessorConfig> {
        self.image.as_ref()
    }

    /// Optional reference to the audio processor configuration.
    #[must_use]
    pub const fn audio(&self) -> Option<&AudioProcessorConfig> {
        self.audio.as_ref()
    }

    /// Primary patch size in pixels, if image configuration is present.
    #[must_use]
    pub const fn patch_size(&self) -> Option<NonZeroU8> {
        match &self.image {
            Some(img) => Some(img.patch_size),
            None => None,
        }
    }

    /// Primary spatial merge factor, if image configuration is present.
    #[must_use]
    pub const fn merge_size(&self) -> Option<NonZeroU8> {
        match &self.image {
            Some(img) => Some(img.spatial_merge_size),
            None => None,
        }
    }

    /// Image normalization mean, if image configuration is present.
    #[must_use]
    pub const fn image_mean(&self) -> Option<[f32; 3]> {
        match &self.image {
            Some(img) => Some(img.image_mean),
            None => None,
        }
    }

    /// Image normalization standard deviation, if image configuration is present.
    #[must_use]
    pub const fn image_std(&self) -> Option<[f32; 3]> {
        match &self.image {
            Some(img) => Some(img.image_std),
            None => None,
        }
    }

    /// Resample filter, if image configuration is present.
    #[must_use]
    pub const fn resample_filter(&self) -> Option<ResampleFilter> {
        match &self.image {
            Some(img) => Some(img.resample),
            None => None,
        }
    }
}
