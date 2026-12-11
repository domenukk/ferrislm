#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod arch;
pub mod arena;
pub mod constants;
pub mod error;
pub mod execution;
pub mod graph;
pub mod loader;
pub mod model;
pub mod modules;

pub mod strata;
pub mod vision;
pub mod weights;
pub(crate) mod weights_kda;

pub use arch::{
    ARCH_ID_BAILING, ArchError, ArchRegistry, Architecture, BailingArch, BailingConfig,
    BailingNamer, Confidence, Detection, DimsField, GgufHparamKey, HparamRequirement, RejectReason,
    TensorName, TensorNamer, TensorRole, WeightPart,
    bailing::{BailingConfig as ModelConfig, RopeParameters},
};
pub use arena::{
    ARENA_BUFFER_ALIGNMENT, ActivationArenaCpu, ActivationArenaGpu, ActivationArenaLayout,
    ArenaPolicy, ArenaRegion, ERR_ARENA_TOO_LARGE, ERR_OUT_OF_BOUNDS,
    ERR_TRAINING_ARENA_CAP_EXCEEDED, ERR_TRAINING_ARENA_ZERO_DIM, MAX_ARENA_BYTES_BUDGET,
    TrainingRetainedArena,
};
pub use constants::*;
pub use error::ModelError;
pub use execution::ModelExecutionSession;
pub use flm_quant::{qmm_invocations, qmv_invocations, reset_matmul_telemetry};
pub use graph::{BarrierPlan, ComputeBarrier, DispatchStep, GraphNode, HazardGuard};
pub use loader::{
    LoadOptions, current_peak_rss_bytes, discover_sibling_mmproj, is_supported_gguf_block_type,
    load_model, load_model_from_dir, load_model_from_dir_base, load_model_from_dir_with_adapters,
    load_model_from_dir_with_arch, load_model_from_dir_with_layer_mask,
    load_model_from_dir_with_options, load_model_from_gguf_file, load_model_from_gguf_store,
    load_model_from_safetensors, load_model_from_safetensors_with_arch, load_model_from_sources,
    load_model_from_sources_with_arch, load_model_with_spec_and_registry, make_dummy_model,
    validate_gguf_tensor_types, validate_weight_scheme_on_registry, validate_weight_scheme_support,
};
pub use model::{
    ALL_STAGE_NAMES, AttentionModule, DecoderLayer, ForwardParams, LayerState, MlpModule, Model,
    ModelState, SNAN_POISON_PATTERN, STAGE_ATTENTION, STAGE_EXPERT_DOWN, STAGE_EXPERT_GATE,
    STAGE_EXPERT_UP, STAGE_FINAL_NORM, STAGE_INPUT_NORM, STAGE_LOGITS, STAGE_MLP_OUT,
    STAGE_POST_ATTN_NORM, STAGE_RESIDUAL, STAGE_ROUTER_LOGITS, STAGE_ROUTER_TOPK,
    ScratchAllocation, ScratchArena, ScratchRegion, ScratchRegionPool, SlotChunkBinding,
    SlotPoolBinding, TappedTensorSnapshot, TensorTapEntry, TensorTapRegistry,
};
pub use modules::{
    BatchedPrerouter, DenseMlp, ExpertBundle, FeatureTopKMode, KdaAttention, KdaConvState,
    KdaRecurrentState, Linear, LoraActivation, LoraDelta, MlaAttention, MlaKvCache, MlaKvEntry,
    MlaKvPage, MoeBlock, PAGE_TOKENS, PocketTtsModel, PrerouterHead, QuantBuffer, QuantLinear,
    RmsNorm, encode_wav_pcm16_mono, parse_invocation_tokens_str,
    parse_lora_activation_from_adapter_config_json, parse_lora_activation_from_gguf,
    parse_lora_activation_from_metadata, parse_lora_activation_from_safetensors,
    quantize_pcm16_sample, quantize_pcm16_scaled, read_lora_activation_from_path,
};
pub use vision::{
    AUDIO_PROJECTOR_KINDS, AudioBlock, AudioConv1d, AudioTower, AudioTowerConfig,
    DEFAULT_RESAMPLER_NUM_QUERIES, DEFAULT_WINDOWED_VIT_WINDOW_SIZE, DeferredMmproj,
    GenericVisionMerger, GenericVisionTower, MediaCacheConfig, MediaCacheError, MediaCacheKey,
    MediaCacheMetrics, MediaEmbeddingCache, MediaSlotHit, MediaSlotIndex, MediaSlotReservation,
    MediaSlotResolution, MmprojLoadedTowers, MmprojMetadata, MmprojPackage, MmprojTensorNamer,
    MmprojTensorRole, PatchEmbeddingKind, ProjectorKind, VISION_PROJECTOR_KINDS_PRIORITY_ORDER,
    VisionActFn, VisionBlock, VisionBlockKind, VisionConfig, VisionMerger, VisionMergerKind,
    VisionTower, VisionTowerSpec, attach_mmproj_gguf_to_model, generate_grid_coords,
    load_mmproj_from_gguf_file, load_mmproj_from_gguf_store, parse_mmproj_metadata,
    register_lazy_mmproj_gguf, validate_mmproj_gguf_header,
};
pub use weights::{ExpectedTensor, WeightError, WeightMap};
