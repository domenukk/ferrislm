//! Multimodal vision pipeline, embedding cache, and tower graph execution (`docs/design/multimodal_tokenizer.md` §5.4-5.5).

#![forbid(unsafe_code)]

pub mod audio;
pub mod block;
pub mod cache;
pub mod config;
pub mod gemma4_audio;
pub mod gemma4_vision;
mod generic_tower;
pub mod image_gen;
pub mod inkling2_vision;
pub mod lazy_mmproj;
pub mod lfm3_mmproj;
pub mod mmproj;
pub mod native_ops;
pub mod native_registry;
pub mod projector_registry;
pub mod qwen3_vl;
pub mod tower;

pub use audio::{
    AudioBlock, AudioConv1d, AudioEncoderKind, AudioProjectorKind, AudioTower, AudioTowerConfig,
    AudioTowerSpec, GEMMA4_UNIFIED_AUDIO_EMBED_DIM, GEMMA4_UNIFIED_AUDIO_SAMPLES_PER_TOKEN,
    GIGACHAT35_OMNI_AUDIO_HIDDEN_SIZE, GenericAudioTower, LFM3_OMNI_AUDIO_HIDDEN_SIZE,
    LFM3_OMNI_AUDIO_MEL_BINS,
};
pub use block::VisionBlock;
pub use cache::{
    MediaCacheConfig, MediaCacheError, MediaCacheKey, MediaCacheMetrics, MediaEmbeddingCache,
    MediaSlotHit, MediaSlotIndex, MediaSlotReservation, MediaSlotResolution,
};
pub use config::{VisionActFn, VisionConfig};
pub use gemma4_audio::{Gemma4AudioConfig, Gemma4AudioEncoder, Gemma4EncodedAudio};
pub use gemma4_vision::{Gemma4EncodedImage, Gemma4VisionConfig, Gemma4VisionEncoder};
pub use image_gen::{
    GeneratedImage, IMAGE_GEN_END_TAG, IMAGE_GEN_START_TAG, ImageEditRequest, ImageGenRequest,
    ImageGeneratorBackend, MAX_DECODE_ALLOC_BYTES, MAX_DECODE_IMAGE_HEIGHT, MAX_DECODE_IMAGE_WIDTH,
    MotFlowMatchingConfig, MotFlowMatchingImageGenerator, MotPixelVelocityHead, OdeSolverKind,
    ResizeFilter, SENSENOVA_U16_MOT_MODEL_ID, TimeShiftConfig, VqImageDecoderConfig,
    VqImageTokenDecoder, decode_rgb8_bounded, encode_rgb_f32_to_png, format_discrete_image_tokens,
    parse_discrete_image_tokens, resize_rgb8_bounded, resize_rgb8_slice,
    strip_discrete_image_token_spans,
};
pub use inkling2_vision::{
    INKLING2_ADAPTER_MERGE_SIZE, INKLING2_NATIVE_PATCH_SIZE, INKLING2_POSEMB_GRID_SIZE,
    INKLING2_PROJECTION_HIDDEN_DIM, INKLING2_TEMPORAL_PATCH_SIZE, INKLING2_TEXT_HIDDEN_SIZE,
    INKLING2_VISION_HIDDEN_SIZE, Inkling2EncodedImage, Inkling2VisionConfig, Inkling2VisionEncoder,
    Inkling2VisionWeights,
};
pub use lazy_mmproj::{
    DeferredMmproj, MmprojLoadedTowers, register_lazy_mmproj_gguf, validate_mmproj_gguf_header,
};
pub use lfm3_mmproj::{
    Lfm3AudioConfig, Lfm3AudioEncoder, Lfm3EncodedAudio, Lfm3EncodedImage, Lfm3VlVisionConfig,
    Lfm3VlVisionEncoder,
};
pub use mmproj::{
    MmprojMetadata, MmprojPackage, MmprojTensorNamer, MmprojTensorRole,
    attach_mmproj_gguf_to_model, load_mmproj_from_gguf_file, load_mmproj_from_gguf_store,
    parse_mmproj_metadata,
};
pub use native_registry::{
    EncodedAudioTokens, EncodedVisionTokens, NativeAudioEncoder, NativeVisionEncoder,
};
pub use projector_registry::{
    ALL_VISION_PROJECTOR_KINDS, AUDIO_PROJECTOR_KINDS, DEFAULT_RESAMPLER_NUM_QUERIES,
    DEFAULT_WINDOWED_VIT_WINDOW_SIZE, GenericVisionMerger, GenericVisionTower, PatchEmbeddingKind,
    ProjectorKind, TRENDING_VISION_PROJECTOR_KINDS, VISION_PROJECTOR_KINDS_PRIORITY_ORDER,
    VisionBlockKind, VisionMergerKind, VisionTowerSpec,
};
pub use qwen3_vl::{Qwen3VlEncodedImage, Qwen3VlVisionConfig, Qwen3VlVisionEncoder};
pub use tower::{VisionMerger, VisionTower, generate_grid_coords};
