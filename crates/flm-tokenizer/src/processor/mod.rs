//! Strongly typed media processor layer for multimodal vision and audio architectures.
//!
//! Provides configuration parsing, geometry inference, and token budget calculation
//! for `HuggingFace` vision-language and audio models (Qwen2-VL, Gemma-3, `LLaVA`, Pixtral, Whisper).

pub mod grid;
pub mod layout;
pub mod parse;
pub mod types;
pub mod video;

pub use grid::{
    GEMMA3_DEFAULT_CROP_SIDE, GEMMA3_GRID_SIDE, IDEFICS3_GRID_SIDE, LLAVA_GRID_SIDE, MediaDims,
    PIXTRAL_MIN_PIXELS, media_grid, smart_resize,
};
pub use layout::{
    AUDIO_BOS_ID, AUDIO_EOS_ID, AUDIO_PAD_ID, FamilyLayoutTokens, GEMMA_BOI_ID, GEMMA_EOI_ID,
    GEMMA_IMAGE_SOFT_ID, GEMMA_NEWLINE, LLAVA_IMAGE_TOKEN_ID, PIXTRAL_IMG_BREAK_ID,
    PIXTRAL_IMG_END_ID, PIXTRAL_IMG_ID, QWEN_IMAGE_PAD, QWEN_VIDEO_PAD, QWEN_VISION_END,
    QWEN_VISION_START, layout, layout_media, layout_media_with_tokens, layout_repeat,
    layout_repeat_with_tokens, layout_video_repeat, layout_video_repeat_with_tokens,
    layout_with_tokens,
};
pub use parse::parse_resample_filter;
pub use types::{
    AudioProcessorConfig, DEFAULT_AUDIO_DOWNSAMPLE_VAL, DEFAULT_AUDIO_HOP_LENGTH,
    DEFAULT_AUDIO_MEL_BINS, DEFAULT_AUDIO_N_FFT, DEFAULT_AUDIO_SAMPLING_RATE,
    DEFAULT_GEMMA3_CROP_SIZE, DEFAULT_GEMMA3_TOKENS_PER_CROP, DEFAULT_IDEFICS3_IMAGE_SIZE,
    DEFAULT_IMAGE_MEAN_RGB, DEFAULT_IMAGE_STD_RGB, DEFAULT_LLAVA_IMAGE_SIZE, DEFAULT_MAX_PIXELS,
    DEFAULT_MERGE_SIZE_VAL, DEFAULT_MIN_PIXELS, DEFAULT_PATCH_SIZE_VAL,
    DEFAULT_PIXTRAL_MAX_IMAGE_SIZE, DEFAULT_PIXTRAL_PATCH_SIZE_VAL, DEFAULT_RESCALE_FACTOR,
    DEFAULT_TEMPORAL_PATCH_SIZE_VAL, ImageProcessorConfig, MediaProcessorKind, ProcessorConfig,
    ResampleFilter,
};
pub use video::{
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES, DEFAULT_VIDEO_MIN_FRAMES, VideoSamplingPolicy,
    linspace_indices,
};

pub use crate::plan::PromptPlan;
