//! Full Model execution graph walking `Vec<LayerPlan>`.

use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use flm_common::{LayerPlan, ModelSpec};
use gpu_compute::ComputeDevice;

use crate::{
    ModelConfig,
    modules::{linear::QuantLinear, norm::RmsNorm},
};

pub mod arch_ext;
mod arch_ext_forward;
pub mod forward;
pub mod graph_weights;
mod host_trim;
pub mod layers;
pub mod mtp_draft;
pub mod multimodal;
pub mod profile;
pub mod qwen4_ext;
pub mod record;
pub mod state;
mod state_ops;
pub mod tap;
pub mod tree_masked;

pub use arch_ext::{
    ArchRuntimeExt, CustomLayerRope, DeepSeekV4AttnLayer, DeepSeekV4OProjDown,
    DeepSeekV4OutputProj, LayerResidualScales, Lfm3ShortConvWeights, MhcLayerSites, MhcModelExt,
    MhcSite, MoeExpertOutputNorms, Qwen4HcMixer, Qwen4HcSite, ResidualScale,
};
pub use forward::get_or_compile_gemma4_rope_table_kernel;
pub(crate) use forward::{
    SCRATCH_H, SCRATCH_H_ATTN, SCRATCH_H_MLP, SCRATCH_H_NORM, SCRATCH_LAST_HIDDEN, SCRATCH_M_IN,
    SCRATCH_PLE_GATE, SCRATCH_PLE_PROJ, SCRATCH_PLE_TOK, scratch_slice,
};
pub use graph_weights::GraphWeights;
pub use layers::{
    AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
    LayerTokenScratch, MlpModule, TokenLayerScratch,
};
pub use mtp_draft::argmax_mtp_logits;
pub use profile::{
    DecodeKernelCategory, DecodeProfiler, DecodeSpan, GPU_ARGMAX_INVALID_TOKEN, KEY_ATTENTION,
    KEY_DENSE, KEY_GATHER_QMV_4BIT, KEY_HEAD, KEY_NORM_AND_ELEMENTWISE, KEY_QMV_4BIT,
    KEY_TOTAL_GPU_MS, KEY_UNATTRIBUTED_MS, STACK_ROUTER_INDICES_CAP, TS_ATTN_END, TS_ATTN_START,
    TS_DECODE_END, TS_DECODE_START, TS_DENSE_END, TS_DENSE_START, TS_HEAD_END, TS_HEAD_START,
    TS_MOE_END, TS_MOE_START,
};
pub use qwen4_ext::{Qwen4IndexerLayer, Qwen4PleLayer};
pub use record::{
    ForwardParams, SNAN_POISON_PATTERN, ScratchAllocation, ScratchArena, ScratchRegion,
    ScratchRegionPool, SlotChunkBinding, SlotPoolBinding,
};
pub use state::{LayerState, ModelState, record_cpu_layer_moe_routing};
pub use tap::{
    ALL_STAGE_NAMES, STAGE_ATTENTION, STAGE_EXPERT_DOWN, STAGE_EXPERT_GATE, STAGE_EXPERT_UP,
    STAGE_FINAL_NORM, STAGE_INPUT_NORM, STAGE_LOGITS, STAGE_MLP_OUT, STAGE_POST_ATTN_NORM,
    STAGE_RESIDUAL, STAGE_ROUTER_LOGITS, STAGE_ROUTER_TOPK, TappedTensorSnapshot, TensorTapEntry,
    TensorTapRegistry,
};

/// Minimum host memory headroom (`2 GiB`) required to issue `WillNeed` advice on mapped embeddings.
const MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const DEBUG_DEFERRED_CHECKPOINT_TOWERS: &str = "DeferredCheckpointTowers";
const DEBUG_FIELD_QUANT_GS: &str = "quant_group_size";
const DEBUG_FIELD_HAS_VISION: &str = "has_vision";
const DEBUG_FIELD_HAS_AUDIO: &str = "has_audio";
const MAX_ARENA_TOKEN_ID_ENTRIES: usize = 64;
const SINGLE_TOKEN_WORD_LEN: usize = 1;
const SUFFIX_QUANT_WEIGHT: &str = ".weight";
const SUFFIX_QUANT_SCALES: &str = ".scales";
const SUFFIX_QUANT_BIASES: &str = ".biases";
const TENSOR_CAND_LM_HEAD: &str = "lm_head";
const TENSOR_CAND_LM_LM_HEAD: &str = "language_model.lm_head";
const TENSOR_CAND_LM_EMBED: &str = "language_model.model.embed_tokens";
const TENSOR_CAND_EMBED: &str = "model.embed_tokens";
const TENSOR_CAND_WORD_EMBED: &str = "model.word_embeddings";
const TENSOR_CAND_PLE_EMBED: &str = "language_model.model.embed_tokens_per_layer";
const TENSOR_CAND_PLE_MODEL_PROJ: &str = "language_model.model.per_layer_model_projection";
const PREFIX_LM_LAYER: &str = "language_model.model.layers.";
const PREFIX_STD_LAYER: &str = "model.layers.";
const MID_SELF_ATTN: &str = ".self_attn.";
const MID_ATTN: &str = ".attn.";
const MID_MLP: &str = ".mlp.";
const NAME_Q_PROJ: &str = "q_proj";
const NAME_K_PROJ: &str = "k_proj";
const NAME_V_PROJ: &str = "v_proj";
const NAME_O_PROJ: &str = "o_proj";
const NAME_GATE_PROJ: &str = "gate_proj";
const NAME_UP_PROJ: &str = "up_proj";
const NAME_DOWN_PROJ: &str = "down_proj";
const SUFFIX_PLE_GATE: &str = ".per_layer_input_gate";
const SUFFIX_PLE_PROJ: &str = ".per_layer_projection";

struct ArenaTokenIdEntry {
    arena_addr: usize,
    arena_weak: std::sync::Weak<dyn gpu_compute::DeviceBuffer>,
    in_token_id_weak: std::sync::Weak<dyn gpu_compute::DeviceBuffer>,
}

fn arena_token_id_registry() -> &'static std::sync::Mutex<Vec<ArenaTokenIdEntry>> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<Vec<ArenaTokenIdEntry>>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Associates a session `arena` with its single-word `in_token_id_buf` via weak handles (`L195.A`).
///
/// Lets Gemma-4 PLE decode bind `in_token_id_buf` directly without CPU writes or VRAM retention.
pub fn register_arena_in_token_id_buf(
    arena: &Arc<dyn gpu_compute::DeviceBuffer>,
    in_token_id_buf: &gpu_compute::TypedBuffer<u32>,
) {
    let mut guard = match arena_token_id_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|e| e.arena_weak.strong_count() > 0 && e.in_token_id_weak.strong_count() > 0);
    let arena_addr = Arc::as_ptr(arena).cast::<()>() as usize;
    let arena_weak = Arc::downgrade(arena);
    let tok_weak = Arc::downgrade(in_token_id_buf.device_buffer());
    if let Some(existing) = guard
        .iter_mut()
        .find(|e| e.arena_addr == arena_addr && std::sync::Weak::ptr_eq(&e.arena_weak, &arena_weak))
    {
        if !std::sync::Weak::ptr_eq(&existing.in_token_id_weak, &tok_weak) {
            existing.in_token_id_weak = tok_weak;
        }
        return;
    }
    if guard.len() >= MAX_ARENA_TOKEN_ID_ENTRIES {
        guard.remove(0);
    }
    guard.push(ArenaTokenIdEntry {
        arena_addr,
        arena_weak,
        in_token_id_weak: tok_weak,
    });
}

/// Resolves the session's `in_token_id_buf` registered for `arena`, verifying both weak handles
/// remain live (`L195.A`).
#[must_use]
pub fn lookup_arena_in_token_id_buf(
    arena: &Arc<dyn gpu_compute::DeviceBuffer>,
) -> Option<gpu_compute::TypedBuffer<u32>> {
    let (aw, tw) = {
        let guard = match arena_token_id_registry().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let arena_addr = Arc::as_ptr(arena).cast::<()>() as usize;
        let arena_weak = Arc::downgrade(arena);
        guard
            .iter()
            .find(|e| {
                e.arena_addr == arena_addr && std::sync::Weak::ptr_eq(&e.arena_weak, &arena_weak)
            })
            .map(|e| {
                (
                    std::sync::Weak::clone(&e.arena_weak),
                    std::sync::Weak::clone(&e.in_token_id_weak),
                )
            })?
    };
    let live_arena = aw.upgrade()?;
    let tok_raw = tw.upgrade()?;
    debug_assert!(Arc::ptr_eq(&live_arena, arena));
    match gpu_compute::TypedBuffer::<u32>::from_raw(tok_raw, gpu_compute::BindingType::Storage) {
        Ok(buf) => match buf.sub_view(0..SINGLE_TOKEN_WORD_LEN) {
            Ok(word_view) => Some(word_view),
            Err(err) => {
                tracing::warn!(error = %err, "lookup_arena_in_token_id_buf sub_view failed");
                None
            }
        },
        Err(err) => {
            tracing::warn!(error = %err, "lookup_arena_in_token_id_buf TypedBuffer reconstruction failed");
            None
        }
    }
}

fn try_restore_zero_copy_linear(
    lin: &mut QuantLinear,
    st: &Arc<flm_safetensors::SafeTensors>,
    base_name: &str,
) -> bool {
    let w_name = format!("{base_name}{SUFFIX_QUANT_WEIGHT}");
    let s_name = format!("{base_name}{SUFFIX_QUANT_SCALES}");
    let b_name = format!("{base_name}{SUFFIX_QUANT_BIASES}");
    if !st
        .desc(&w_name)
        .is_some_and(|d| d.dtype == flm_common::DType::U32)
        || st.desc(&s_name).is_none()
        || st.desc(&b_name).is_none()
    {
        return false;
    }
    let zc_w = match crate::modules::QuantBuffer::from_safetensors(st, &w_name) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(tensor = %w_name, error = %err, "ZeroCopy weight restore skipped");
            return false;
        }
    };
    let zc_s = match crate::modules::QuantBuffer::from_safetensors_float(st, &s_name) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(tensor = %s_name, error = %err, "ZeroCopy scales restore skipped");
            return false;
        }
    };
    let zc_b = match crate::modules::QuantBuffer::from_safetensors_float(st, &b_name) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(tensor = %b_name, error = %err, "ZeroCopy biases restore skipped");
            return false;
        }
    };
    if zc_w.len() == lin.w_q.len()
        && zc_s.len() == lin.scales.len()
        && zc_b.len() == lin.biases.len()
    {
        lin.w_q = zc_w;
        lin.scales = zc_s;
        lin.biases = zc_b;
        return true;
    }
    false
}

fn release_repacked_affine4_linear(
    lin: &mut QuantLinear,
    st: Option<&Arc<flm_safetensors::SafeTensors>>,
    candidates: &[&str],
) {
    if lin.device_weights.is_some() {
        return;
    }
    let is_repacked_affine4 = matches!(
        &lin.w_q,
        crate::modules::QuantBuffer::RepackedTile4x8 { tile, .. }
            if matches!(tile.as_ref(), crate::modules::RepackedTiles::Affine4Bf16(_))
    );
    if !is_repacked_affine4 {
        return;
    }
    if let Some(archive) = st {
        for &cand in candidates {
            if try_restore_zero_copy_linear(lin, archive, cand) {
                return;
            }
        }
    }
    if let Some((w_q, scales, biases)) = lin
        .repacked_tile_4x8()
        .and_then(crate::modules::RepackedTiles::unpack_affine4_bf16)
    {
        lin.w_q = crate::modules::QuantBuffer::Owned(w_q);
        lin.scales = crate::modules::QuantBuffer::Owned(scales);
        lin.biases = crate::modules::QuantBuffer::Owned(biases);
    }
}

static NEXT_MODEL_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

fn allocate_model_instance_id() -> u64 {
    NEXT_MODEL_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Deferred `SafeTensors` source for loading `vision_tower` and `audio_tower` weights on first multimodal input.
#[derive(Clone)]
pub struct DeferredCheckpointTowers {
    /// Backing `SafeTensors` archive (`mmap` on native, OPFS `FileBacking` on `wasm32`).
    pub safetensors: Arc<flm_safetensors::SafeTensors>,
    /// Quantization group size for checkpoint multimodal projection matrices.
    pub quant_group_size: usize,
    /// Whether validated `vision_tower` + `embed_vision` headers are present.
    pub has_vision: bool,
    /// Whether validated `audio_tower` + `embed_audio` headers are present.
    pub has_audio: bool,
}

impl std::fmt::Debug for DeferredCheckpointTowers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(DEBUG_DEFERRED_CHECKPOINT_TOWERS)
            .field(DEBUG_FIELD_QUANT_GS, &self.quant_group_size)
            .field(DEBUG_FIELD_HAS_VISION, &self.has_vision)
            .field(DEBUG_FIELD_HAS_AUDIO, &self.has_audio)
            .finish_non_exhaustive()
    }
}

/// Full Flm causal language model.
#[derive(Debug)]
pub struct Model {
    /// Monotonic process-unique model instance identifier (immune to allocator address reuse).
    instance_id: u64,
    /// Compute context.
    pub context: Arc<dyn ComputeDevice>,
    /// Architecture configuration.
    pub config: ModelConfig,
    /// Canonical architecture specification this model was built from.
    ///
    /// This is the authoritative description of the checkpoint: unlike
    /// [`ModelConfig`], which is the Bailing-shaped configuration schema and
    /// therefore cannot round-trip a foreign architecture's per-layer attention
    /// kinds, `spec` always matches [`Model::layers`] and [`Model::plans`].
    pub(crate) spec: ModelSpec,
    /// Execution plan per layer.
    pub plans: Vec<LayerPlan>,
    /// Word token embeddings (4-bit affine).
    pub word_embeddings: QuantLinear,
    /// Transformer decoder hidden layers.
    pub layers: Vec<DecoderLayer>,
    /// Optional in-model Multi-Token Prediction (`MTP` / `nextn`) predictor blocks loaded on head/full nodes.
    pub mtp_layers: Vec<crate::modules::mtp::NativeMtpModule>,
    /// Final `RMSNorm` before LM head.
    pub norm: RmsNorm,
    /// Language model projection head (4-bit affine).
    pub lm_head: QuantLinear,
    /// Optional low-rank `LoRA` delta bound to the language-model projection head (`L179.A`).
    pub lm_head_lora: Option<crate::modules::lora::LoraDelta>,
    /// Canonical 32-byte `LoRA` adapter-set digest when bound via `flm-runtime` (`[0; 32]` when unbound).
    pub lora_adapter_digest: [u8; 32],
    /// Post-layer hidden clip bound (alpha), if enabled by architecture quirks.
    pub hidden_clip: Option<f32>,
    /// Optional final logit `tanh` soft-capping bound (`tanh(logits / cap) * cap`, e.g. `30.0` on `GigaChat-4`).
    pub final_logit_softcapping: Option<f32>,
    /// Counter recording every time the Trap T1 NaN/clip guard triggered.
    pub clip_guard_counter: Arc<AtomicUsize>,
    /// Cached device kernel registry compiled once for this model's context.
    pub cached_kernels: Arc<std::sync::OnceLock<Arc<flm_ops::registry::KernelRegistry>>>,
    /// Single-flight lock preventing duplicate concurrent kernel compilations on cold init.
    cached_kernels_init: Arc<std::sync::Mutex<Option<Arc<flm_ops::registry::KernelRegistry>>>>,
    /// Cached device-resident weights uploaded once for this model.
    pub cached_graph_weights: Arc<std::sync::OnceLock<Arc<GraphWeights>>>,
    /// Single-flight lock preventing duplicate concurrent `GraphWeights` uploads on cold init.
    cached_graph_weights_init: Arc<std::sync::Mutex<Option<Arc<GraphWeights>>>>,
    /// Optional weak reference to parent base-model [`GraphWeights`] cache for zero-copy `LoRA`
    /// overlays without extending base VRAM lifetime past base model drop (`L179.A`).
    pub lora_base_graph_weights: Option<std::sync::Weak<std::sync::OnceLock<Arc<GraphWeights>>>>,
    /// Optional memory-mapped expert weight store for background I/O streaming.
    pub expert_store: Option<Arc<flm_stream::ExpertStore>>,
    /// Optional batched prerouter head collection evaluated in a single stacked dispatch.
    pub batched_prerouter: Option<crate::modules::prerouter::BatchedPrerouter>,
    /// Optional directory path where the model was loaded from.
    pub model_dir: Option<std::path::PathBuf>,
    /// Optional Gemma 4 E4B model and per-layer extensions.
    pub gemma4_ext: Option<Arc<Gemma4ModelExt>>,
    /// Optional multi-stream Hyper-Connection (`mHC` / `Qwen4` 4-stream `HC`) runtime extension.
    pub mhc_ext: Option<Arc<MhcModelExt>>,
    /// Optional per-layer late-2026 runtime extensions (`Ergo`, `LFM3`, `DeepSeek-V4`).
    pub arch_ext: Option<Arc<ArchRuntimeExt>>,
    /// Optional `black-forest-labs/flung-8b` `TextDiT` continuous flow-map runtime (`Track L208.C`).
    pub flung_runtime: Option<Arc<crate::modules::flung::FlungRuntime>>,
    /// Optional `Qwen3-TTS` 15-codebook acoustic `code_predictor` runtime (`Track L208.C`).
    pub qwen3_tts_code_predictor: Option<Arc<crate::loader::layers::Qwen3TtsCodePredictor>>,
    /// Optional end-to-end `GenericLoopedSchedule` runtime (`SenseNova-Loop`, `Ouro`, `Huginn`, `Track L208.C`).
    pub looped_runtime: Option<Arc<crate::modules::looped_core::generic_loop::ModelLoopedRuntime>>,
    /// Optional `UltravoxModel` audio `multi_modal_projector` runtime (`Track L208.C`).
    pub ultravox_projector: Option<Arc<crate::loader::layers::UltravoxAudioProjector>>,
    /// Optional explicit multimodal [`crate::modules::vision::VisionPatchProjector`].
    pub vision_projector: Option<Arc<crate::modules::vision::VisionPatchProjector>>,
    /// Optional explicit multimodal [`crate::modules::audio::AudioEncoder`].
    pub audio_encoder: Option<Arc<crate::modules::audio::AudioEncoder>>,
    /// Optional deferred `SafeTensors` multimodal tower source materialized on first image/audio input.
    pub deferred_checkpoint_towers: Option<DeferredCheckpointTowers>,
    /// Optional validated lazy `mmproj-*.gguf` descriptor materialized on first multimodal input.
    pub deferred_mmproj: Option<crate::vision::DeferredMmproj>,
    /// Optional explicit checkpoint RVQ [`crate::modules::audio::AudioSpeechDecoder`] (`L167.A.2`).
    pub speech_vocoder: Option<Arc<crate::modules::audio::AudioSpeechDecoder>>,
    /// Optional embedded tokenizer vocabulary tokens extracted from GGUF (`L144.A.1`).
    pub embedded_tokenizer_tokens: Option<Vec<String>>,
    /// Optional chat template string extracted from GGUF (`L144.A.1`).
    pub chat_template: Option<String>,
    /// Cached fallback [`crate::modules::vision::VisionPatchProjector`] derived deterministically from model embeddings.
    pub cached_vision_projector:
        Arc<std::sync::OnceLock<Arc<crate::modules::vision::VisionPatchProjector>>>,
    /// Cached fallback [`crate::modules::audio::AudioEncoder`] derived deterministically from model embeddings.
    pub cached_audio_encoder: Arc<std::sync::OnceLock<Arc<crate::modules::audio::AudioEncoder>>>,
    /// Cached [`crate::modules::audio::AudioMelFrontend`] for 80-bin log-Mel spectrogram extraction.
    pub cached_audio_mel_frontend:
        Arc<std::sync::OnceLock<Arc<crate::modules::audio::AudioMelFrontend>>>,
    /// Cached reusable `GpuDecodeState` (`Arc<GpuDecodeState>` type-erased as `Arc<dyn std::any::Any + Send + Sync>`)
    /// so sequential sessions reuse uploaded prerouter/cascade stages and scratch buffers without re-quantizing or reallocating.
    pub cached_gpu_decode_state:
        Arc<std::sync::Mutex<Option<Arc<dyn std::any::Any + Send + Sync>>>>,
}

impl Model {
    /// Create a new model instance.
    ///
    /// The architecture specification is derived from `config`; loaders that
    /// resolved a non-Bailing architecture must install the authoritative
    /// specification with [`Model::with_spec`].
    #[must_use]
    pub fn new(
        context: Arc<dyn ComputeDevice>,
        config: ModelConfig,
        plans: Vec<LayerPlan>,
        word_embeddings: QuantLinear,
        layers: Vec<DecoderLayer>,
        norm: RmsNorm,
        lm_head: QuantLinear,
    ) -> Self {
        let spec = config.to_spec();
        let hidden_clip = spec.quirks.hidden_clip;
        Self {
            instance_id: allocate_model_instance_id(),
            context,
            config,
            spec,
            plans,
            word_embeddings,
            layers,
            mtp_layers: Vec::new(),
            norm,
            lm_head,
            lm_head_lora: None,
            lora_adapter_digest: [0_u8; 32],
            hidden_clip,
            final_logit_softcapping: None,
            clip_guard_counter: Arc::new(AtomicUsize::new(0)),
            cached_kernels: Arc::new(std::sync::OnceLock::new()),
            cached_kernels_init: Arc::new(std::sync::Mutex::new(None)),
            cached_graph_weights: Arc::new(std::sync::OnceLock::new()),
            cached_graph_weights_init: Arc::new(std::sync::Mutex::new(None)),
            lora_base_graph_weights: None,
            expert_store: None,
            batched_prerouter: None,
            model_dir: None,
            gemma4_ext: None,
            mhc_ext: None,
            arch_ext: None,
            flung_runtime: None,
            qwen3_tts_code_predictor: None,
            looped_runtime: None,
            ultravox_projector: None,
            vision_projector: None,
            audio_encoder: None,
            deferred_checkpoint_towers: None,
            deferred_mmproj: None,
            speech_vocoder: None,
            embedded_tokenizer_tokens: None,
            chat_template: None,
            cached_vision_projector: Arc::new(std::sync::OnceLock::new()),
            cached_audio_encoder: Arc::new(std::sync::OnceLock::new()),
            cached_audio_mel_frontend: Arc::new(std::sync::OnceLock::new()),
            cached_gpu_decode_state: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Attach Gemma 4 E4B model-level and per-layer extensions.
    #[must_use]
    pub fn with_gemma4_ext(mut self, ext: Gemma4ModelExt) -> Self {
        self.gemma4_ext = Some(Arc::new(ext));
        self.sync_gemma4_shared_kv_spec();
        self.trim_gpu_gemma4_repacked_host_copies();
        let _trimmed = self.trim_gpu_uploaded_repacked_host_copies();
        self
    }

    /// Configure optional final logit `tanh` soft-capping (`tanh(logits / cap) * cap`, `GigaChat-4`).
    #[must_use]
    pub const fn with_final_logit_softcapping(mut self, cap: Option<f32>) -> Self {
        self.final_logit_softcapping = cap;
        self
    }

    /// Returns the active positive finite final-logit `tanh` soft-cap threshold (`Some(cap)` with
    /// `cap.is_finite() && cap > 0.0`), checking [`Self::final_logit_softcapping`] first and falling
    /// back to `gemma4_ext.final_logit_softcap`. Non-positive or non-finite values are filtered out
    /// before fallback so `Some(0.0)` never shadows a positive extension soft-cap.
    #[must_use]
    pub fn effective_final_logit_softcap(&self) -> Option<f32> {
        let valid = |c: &f32| c.is_finite() && *c > 0.0;
        self.final_logit_softcapping.filter(valid).or_else(|| {
            self.gemma4_ext
                .as_deref()
                .and_then(|ext| ext.final_logit_softcap)
                .filter(valid)
        })
    }

    /// Returns `true` when GPU prefill must execute via exact per-token GPU decode steps
    /// (models with low-rank `GatedNorm`, `pre_post` sandwich norms, clamped `SwiGLU`,
    /// sigmoid-gated `GatedDeltaNet`, elementwise `MLA` output gates, custom `MLA` `RoPE`
    /// tables, or non-Gemma4 final logit soft-capping).
    #[must_use]
    pub fn requires_per_token_gpu_prefill(&self) -> bool {
        if self.norm.has_lowrank_gate()
            || self.has_runtime_extensions()
            || (self.gemma4_ext.is_none()
                && self
                    .final_logit_softcapping
                    .is_some_and(|c| c.is_finite() && c > 0.0))
            || graph_weights::affine_bits::model_has_affine_bits_weights(self)
        {
            return true;
        }
        self.layers.iter().filter(|l| l.is_active()).any(|layer| {
            if layer.has_sandwich_or_gated_norms() {
                return true;
            }
            let attn_needs = match &layer.attention {
                AttentionModule::Kda(kda) => kda.use_sigmoid_gate || kda.allow_neg_eigval,
                AttentionModule::Mla(mla) => {
                    mla.q_a_layernorm.has_lowrank_gate()
                        || mla.kv_a_layernorm.has_lowrank_gate()
                        || mla.uses_custom_rope_table()
                        || mla
                            .g_proj
                            .as_ref()
                            .is_some_and(|g| g.out_features != mla.num_heads)
                }
                AttentionModule::Gqa(gqa) => {
                    gqa.o_bias.is_some()
                        || gqa.attn_sinks.is_some()
                        || gqa.head_attn_gate_proj.is_some()
                }
                AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => false,
            };
            let mlp_needs = match &layer.mlp {
                MlpModule::Dense(d) => d.swiglu_limit > 0.0,
                MlpModule::Moe(m) => {
                    m.swiglu_limit > 0.0
                        || m.effective_swiglu_variant().is_custom()
                        || m.router_bias.is_some()
                        || m.has_expert_biases()
                        || m.is_mxfp4_experts()
                }
            };
            attn_needs || mlp_needs
        })
    }

    /// Set the model root directory.
    #[must_use]
    pub fn with_model_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.model_dir = Some(dir);
        self
    }

    /// Return the model root directory if known.
    #[must_use]
    pub fn model_dir(&self) -> Option<&std::path::Path> {
        self.model_dir.as_deref()
    }

    /// Install the authoritative architecture specification resolved at load time.
    ///
    /// [`ModelConfig`] is the Bailing configuration schema, so `config.to_spec`
    /// silently mis-describes checkpoints of any other architecture (for example
    /// reporting MLA layers for a Qwen3.5 KDA/GQA hybrid). Loaders therefore pass
    /// the adapter-produced specification here, and every runtime decision derived
    /// from it (hidden clip, expert bundle layout) is recomputed.
    #[must_use]
    pub fn with_spec(mut self, spec: ModelSpec) -> Self {
        self.hidden_clip = spec.quirks.hidden_clip;
        self.spec = spec;
        self.sync_spec_to_gqa_layers();
        self.sync_spec_to_mtp_layers();
        self.sync_gemma4_shared_kv_spec();
        self
    }

    fn sync_spec_to_gqa_layers(&mut self) {
        let attn_mult = self.spec.quirks.attention_multiplier();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            let AttentionModule::Gqa(ref mut gqa) = layer.attention else {
                continue;
            };
            if let Some(plan) = self.spec.layers.get(idx)
                && let Some(flm_common::AttentionSpec::Gqa(g)) =
                    self.spec.attn_cfgs.get(plan.attn_cfg.get())
            {
                let mut updated = gqa.clone().with_rope_mode(g.rope_mode);
                if g.rope_mode == flm_common::GqaRopeMode::Rotary && updated.inv_freqs().is_empty()
                {
                    let mut layer_rope = self.spec.rope.clone();
                    layer_rope.theta = updated.rope_theta;
                    updated = updated.with_rope_spec(&layer_rope);
                }
                if let Some(scale) = attn_mult {
                    updated = updated.with_attention_scale(scale);
                }
                *gqa = updated;
            } else if let Some(scale) = attn_mult {
                *gqa = gqa.clone().with_attention_scale(scale);
            }
        }
    }

    /// Return the optional token-embedding multiplier from [`ModelSpec::quirks`] (`Granite` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub fn embedding_multiplier(&self) -> Option<f32> {
        self.spec.quirks.embedding_multiplier()
    }

    /// Return the optional attention $QK^\top$ softmax multiplier from [`ModelSpec::quirks`] (`Granite`, `L179.C`).
    #[must_use]
    pub fn attention_multiplier(&self) -> Option<f32> {
        self.spec.quirks.attention_multiplier()
    }

    /// Return the optional residual sub-layer multiplier from [`ModelSpec::quirks`] (`Granite` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub fn residual_multiplier(&self) -> Option<f32> {
        self.spec.quirks.residual_multiplier()
    }

    /// Return the optional final `lm_head` logit scale from [`ModelSpec::quirks`] (`Granite` / `Cohere-2` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub fn logit_scale(&self) -> Option<f32> {
        self.spec.quirks.logit_scale()
    }

    fn sync_gemma4_shared_kv_spec(&mut self) {
        let Some(ref ext) = self.gemma4_ext else {
            return;
        };
        for (idx, le) in ext.layers.iter().enumerate() {
            if le.kv_shared_from.is_none() {
                continue;
            }
            let Some(spec_layer) = self.spec.layers.get(idx).copied() else {
                continue;
            };
            let Some(flm_common::AttentionSpec::Gqa(mut gqa_spec)) =
                self.spec.attn_cfgs.get(spec_layer.attn_cfg.get()).cloned()
            else {
                continue;
            };
            if gqa_spec.kv_heads.get() == 0 {
                continue;
            }
            gqa_spec.kv_heads = flm_common::HeadCount::new(0);
            let target_spec = flm_common::AttentionSpec::Gqa(gqa_spec);
            let zero_cfg_idx = if let Some(pos) = self
                .spec
                .attn_cfgs
                .iter()
                .position(|existing| *existing == target_spec)
            {
                pos
            } else {
                let pos = self.spec.attn_cfgs.len();
                self.spec.attn_cfgs.push(target_spec);
                pos
            };
            match u16::try_from(zero_cfg_idx) {
                Ok(cfg_u16) => {
                    let new_cfg = flm_common::CfgIdx::new(cfg_u16);
                    if let Some(sl) = self.spec.layers.get_mut(idx) {
                        sl.attn_cfg = new_cfg;
                    }
                    if let Some(pl) = self.plans.get_mut(idx) {
                        pl.attn_cfg = new_cfg;
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        layer_idx = idx,
                        zero_cfg_idx,
                        error = %err,
                        "Gemma-4 shared-KV attn_cfg index overflows u16"
                    );
                }
            }
        }
    }

    /// Return the monotonic process-unique instance identifier of this [`Model`] (`L179.A`).
    #[must_use]
    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Return the authoritative architecture specification of this model.
    #[must_use]
    pub const fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Attach a memory-mapped [`flm_stream::ExpertStore`] to this model for streaming expert I/O.
    #[must_use]
    pub fn with_expert_store(mut self, store: Arc<flm_stream::ExpertStore>) -> Self {
        self.expert_store = Some(store);
        self
    }

    /// Clone this model onto a freshly created compute context after device loss (DESIGN §8.3).
    ///
    /// Host-side weights, plans and the authoritative [`ModelSpec`] are preserved; everything
    /// bound to the dead device — the compiled kernel registry, the uploaded graph weights and
    /// the clip guard counter — is reset. Keeping the field list here, next to the struct,
    /// means a newly added field can never be silently dropped by a caller rebuilding a model.
    #[must_use]
    pub fn rebind_context(&self, context: Arc<dyn ComputeDevice>) -> Self {
        Self {
            instance_id: allocate_model_instance_id(),
            context,
            config: self.config.clone(),
            spec: self.spec.clone(),
            plans: self.plans.clone(),
            word_embeddings: self.word_embeddings.clone(),
            layers: self.layers.clone(),
            mtp_layers: self.mtp_layers.clone(),
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            lm_head_lora: self.lm_head_lora.clone(),
            lora_adapter_digest: self.lora_adapter_digest,
            hidden_clip: self.hidden_clip,
            final_logit_softcapping: self.final_logit_softcapping,
            clip_guard_counter: Arc::new(AtomicUsize::new(0)),
            cached_kernels: Arc::new(std::sync::OnceLock::new()),
            cached_kernels_init: Arc::new(std::sync::Mutex::new(None)),
            cached_graph_weights: Arc::new(std::sync::OnceLock::new()),
            cached_graph_weights_init: Arc::new(std::sync::Mutex::new(None)),
            lora_base_graph_weights: None,
            expert_store: self.expert_store.clone(),
            batched_prerouter: self.batched_prerouter.clone(),
            model_dir: self.model_dir.clone(),
            gemma4_ext: self.gemma4_ext.clone(),
            mhc_ext: self.mhc_ext.clone(),
            arch_ext: self.arch_ext.clone(),
            flung_runtime: self.flung_runtime.clone(),
            qwen3_tts_code_predictor: self.qwen3_tts_code_predictor.clone(),
            looped_runtime: self.looped_runtime.clone(),
            ultravox_projector: self.ultravox_projector.clone(),
            vision_projector: self.vision_projector.clone(),
            audio_encoder: self.audio_encoder.clone(),
            deferred_checkpoint_towers: self.deferred_checkpoint_towers.clone(),
            deferred_mmproj: self.deferred_mmproj.clone(),
            speech_vocoder: self.speech_vocoder.clone(),
            embedded_tokenizer_tokens: self.embedded_tokenizer_tokens.clone(),
            chat_template: self.chat_template.clone(),
            cached_vision_projector: Arc::clone(&self.cached_vision_projector),
            cached_audio_encoder: Arc::clone(&self.cached_audio_encoder),
            cached_audio_mel_frontend: Arc::clone(&self.cached_audio_mel_frontend),
            cached_gpu_decode_state: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Attach deferred `SafeTensors` multimodal tower descriptors materialized on first image/audio input.
    #[must_use]
    pub fn with_deferred_checkpoint_towers(mut self, deferred: DeferredCheckpointTowers) -> Self {
        self.deferred_checkpoint_towers = Some(deferred);
        self.trim_gpu_gemma4_repacked_host_copies();
        let _trimmed = self.trim_gpu_uploaded_repacked_host_copies();
        self
    }

    /// Releases duplicate host `RepackedTile4x8` heap copies on GPU Gemma-4 models (`L195.A`).
    ///
    /// Restores zero-copy `SafeTensors` views when backed by an archive, or unpacks once in place.
    fn trim_gpu_gemma4_repacked_host_copies(&mut self) {
        if self.gemma4_ext.is_none()
            || crate::modules::linear::is_cpu_reference_device(self.context.as_ref())
        {
            return;
        }
        let st_opt = self
            .deferred_checkpoint_towers
            .as_ref()
            .map(|d| Arc::clone(&d.safetensors))
            .or_else(|| {
                self.gemma4_ext
                    .as_deref()
                    .and_then(|e| e.per_layer_embed.as_ref())
                    .and_then(|p| {
                        p.embed_tokens_per_layer
                            .w_q
                            .zero_copy_safetensors_range()
                            .map(|(s, _)| Arc::clone(s))
                    })
            })
            .or_else(|| {
                self.word_embeddings
                    .w_q
                    .zero_copy_safetensors_range()
                    .map(|(s, _)| Arc::clone(s))
            });
        let st = st_opt.as_ref();
        release_repacked_affine4_linear(
            &mut self.lm_head,
            st,
            &[
                TENSOR_CAND_LM_HEAD,
                TENSOR_CAND_LM_LM_HEAD,
                TENSOR_CAND_LM_EMBED,
                TENSOR_CAND_EMBED,
                TENSOR_CAND_WORD_EMBED,
            ],
        );
        if self.config.tie_word_embeddings
            && self.word_embeddings.in_features == self.lm_head.in_features
            && self.word_embeddings.out_features == self.lm_head.out_features
        {
            self.word_embeddings = self.lm_head.clone();
        } else {
            release_repacked_affine4_linear(
                &mut self.word_embeddings,
                st,
                &[
                    TENSOR_CAND_LM_EMBED,
                    TENSOR_CAND_EMBED,
                    TENSOR_CAND_WORD_EMBED,
                ],
            );
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let AttentionModule::Gqa(ref mut gqa) = layer.attention {
                if !gqa.attn_output_gate {
                    let c0 = format!("{PREFIX_LM_LAYER}{l}{MID_SELF_ATTN}{NAME_Q_PROJ}");
                    let c1 = format!("{PREFIX_STD_LAYER}{l}{MID_SELF_ATTN}{NAME_Q_PROJ}");
                    let c2 = format!("{PREFIX_STD_LAYER}{l}{MID_ATTN}{NAME_Q_PROJ}");
                    release_repacked_affine4_linear(
                        &mut gqa.q_proj,
                        st,
                        &[c0.as_str(), c1.as_str(), c2.as_str()],
                    );
                }
                for (proj, nm) in [
                    (&mut gqa.k_proj, NAME_K_PROJ),
                    (&mut gqa.v_proj, NAME_V_PROJ),
                    (&mut gqa.o_proj, NAME_O_PROJ),
                ] {
                    let c0 = format!("{PREFIX_LM_LAYER}{l}{MID_SELF_ATTN}{nm}");
                    let c1 = format!("{PREFIX_STD_LAYER}{l}{MID_SELF_ATTN}{nm}");
                    let c2 = format!("{PREFIX_STD_LAYER}{l}{MID_ATTN}{nm}");
                    release_repacked_affine4_linear(
                        proj,
                        st,
                        &[c0.as_str(), c1.as_str(), c2.as_str()],
                    );
                }
            }
            if let MlpModule::Dense(ref mut dense) = layer.mlp {
                for (proj, nm) in [
                    (&mut dense.gate_proj, NAME_GATE_PROJ),
                    (&mut dense.up_proj, NAME_UP_PROJ),
                    (&mut dense.down_proj, NAME_DOWN_PROJ),
                ] {
                    let c0 = format!("{PREFIX_LM_LAYER}{l}{MID_MLP}{nm}");
                    let c1 = format!("{PREFIX_STD_LAYER}{l}{MID_MLP}{nm}");
                    release_repacked_affine4_linear(proj, st, &[c0.as_str(), c1.as_str()]);
                }
            }
        }
        if let Some(ref mut ext_arc) = self.gemma4_ext {
            let ext = Arc::make_mut(ext_arc);
            if let Some(ref mut ple) = ext.per_layer_embed {
                release_repacked_affine4_linear(
                    &mut ple.embed_tokens_per_layer,
                    st,
                    &[TENSOR_CAND_PLE_EMBED],
                );
                release_repacked_affine4_linear(
                    &mut ple.per_layer_model_projection,
                    st,
                    &[TENSOR_CAND_PLE_MODEL_PROJ],
                );
            }
            for (l, le) in ext.layers.iter_mut().enumerate() {
                if let Some(ref mut gate) = le.per_layer_input_gate {
                    let c = format!("{PREFIX_LM_LAYER}{l}{SUFFIX_PLE_GATE}");
                    release_repacked_affine4_linear(gate, st, &[c.as_str()]);
                }
                if let Some(ref mut proj) = le.per_layer_projection {
                    let c = format!("{PREFIX_LM_LAYER}{l}{SUFFIX_PLE_PROJ}");
                    release_repacked_affine4_linear(proj, st, &[c.as_str()]);
                }
            }
        }
    }

    /// Attach embedded vocabulary tokens extracted from GGUF (`L144.A.1`).
    #[must_use]
    pub fn with_embedded_tokenizer_tokens(mut self, tokens: Vec<String>) -> Self {
        self.embedded_tokenizer_tokens = Some(tokens);
        self
    }

    /// Attach chat template extracted from GGUF (`L144.A.1`).
    #[must_use]
    pub fn with_chat_template(mut self, template: String) -> Self {
        self.chat_template = Some(template);
        self
    }

    /// Return whether this model has any loaded prerouter heads.
    #[must_use]
    pub fn has_prerouter(&self) -> bool {
        self.batched_prerouter.is_some() || self.layers.iter().any(|l| l.prerouter.is_some())
    }

    /// Returns `true` if any decoder layer or `lm_head` has an active `LoRA` delta adapter.
    #[must_use]
    pub fn has_active_lora(&self) -> bool {
        self.lm_head_lora.is_some() || self.layers.iter().any(DecoderLayer::has_active_lora)
    }

    /// Returns `true` if any active decoder layer uses a first-class `Mamba-2` or `RWKV-7`
    /// recurrent state-space block (`L179.C`).
    #[must_use]
    pub fn has_recurrent_ssm_layers(&self) -> bool {
        self.layers.iter().any(|layer| {
            layer.is_active()
                && matches!(
                    layer.attention,
                    AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_)
                )
        })
    }

    /// Returns `true` when any decoder layer or layer plan executes `Mamba2` or `Rwkv7` recurrent state-space / WKV steps (`L179.C`).
    #[must_use]
    pub fn has_pure_recurrent_layers(&self) -> bool {
        self.has_recurrent_ssm_layers()
            || self.spec.layers.iter().any(|p| {
                matches!(
                    p.attention,
                    flm_common::AttentionKind::Mamba2 | flm_common::AttentionKind::Rwkv7
                )
            })
    }

    /// Sum of resident weight bytes across all active decoder layers (`L162.C.1`).
    #[must_use]
    pub fn active_layer_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.is_active())
            .map(DecoderLayer::resident_weight_bytes)
            .sum()
    }

    /// Compute the byte size of one expert bundle for this model (`0` for dense models).
    #[must_use]
    pub fn expert_bundle_bytes(&self) -> usize {
        let from_spec = self.spec.expert_bundle_bytes();
        if from_spec > 0 {
            return from_spec;
        }
        for layer in &self.layers {
            if let MlpModule::Moe(ref moe) = layer.mlp
                && let Some(first) = moe.experts.first()
            {
                return first.bundle_bytes();
            }
        }
        0
    }

    /// Create execution state for this model's layers and hidden dimension.
    #[must_use]
    pub fn create_state(&self) -> ModelState {
        let mut state = ModelState::for_model(self);
        if let Some(ref looped) = self.looped_runtime
            && let Err(err) = looped.ensure_logical_layer_states(self, &mut state)
        {
            tracing::warn!(%err, "create_state looped logical layer expansion skipped");
        }
        state.ensure_scratch_capacity(self.config.hidden_size);
        state
    }

    /// Return the compiled kernel registry for this model's device context, compiling it once if needed.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if shader compilation fails.
    pub fn ensure_kernels(&self) -> flm_common::Result<Arc<flm_ops::registry::KernelRegistry>> {
        if let Some(kernels) = self.cached_kernels.get() {
            return Ok(Arc::clone(kernels));
        }
        let compiled = {
            let mut init_slot = self
                .cached_kernels_init
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(kernels) = self.cached_kernels.get() {
                return Ok(Arc::clone(kernels));
            }
            if let Some(kernels) = init_slot.as_ref() {
                Arc::clone(kernels)
            } else {
                let device: Arc<dyn ComputeDevice> = Arc::clone(&self.context);
                let built =
                    Arc::new(flm_ops::registry::KernelRegistry::new(device).map_err(|e| {
                        flm_common::Error::Compute(format!(
                            "Failed to compile kernel registry: {e}"
                        ))
                    })?);
                *init_slot = Some(Arc::clone(&built));
                built
            }
        };
        Ok(Arc::clone(self.cached_kernels.get_or_init(|| compiled)))
    }

    /// Return the device-resident graph weights for this model, uploading them once if needed.
    ///
    /// Ensure GPU graph weights are uploaded and cached on the device.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if weight validation or device upload fails.
    pub fn ensure_graph_weights(&self) -> flm_common::Result<Arc<GraphWeights>> {
        self.ensure_graph_weights_with_residency(graph_weights::ExpertResidency::Static)
    }

    /// Ensure GPU graph weights are uploaded and cached on the device with specified expert residency.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if weight validation or device upload fails.
    pub fn ensure_graph_weights_with_residency(
        &self,
        residency: graph_weights::ExpertResidency,
    ) -> flm_common::Result<Arc<GraphWeights>> {
        if let Some(weights) = self.cached_graph_weights.get() {
            return Ok(Arc::clone(weights));
        }
        let (uploaded, is_lora_overlay) = {
            let mut init_slot = self
                .cached_graph_weights_init
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(weights) = self.cached_graph_weights.get() {
                return Ok(Arc::clone(weights));
            }
            if let Some(weights) = init_slot.as_ref() {
                (Arc::clone(weights), true)
            } else if let Some(ref base_weak) = self.lora_base_graph_weights
                && let Some(base_lock) = base_weak.upgrade()
            {
                let base_gw = if let Some(existing) = base_lock.get() {
                    Arc::clone(existing)
                } else {
                    let uploaded_base =
                        Arc::new(GraphWeights::upload_base_stripped(self, residency)?);
                    Arc::clone(base_lock.get_or_init(|| uploaded_base))
                };
                let overlay = Arc::new(GraphWeights::upload_lora_overlay(&base_gw, self)?);
                (Arc::clone(init_slot.insert(overlay)), true)
            } else {
                let built = Arc::new(GraphWeights::upload_with_residency(self, residency)?);
                (Arc::clone(init_slot.insert(built)), false)
            }
        };
        let cached = Arc::clone(self.cached_graph_weights.get_or_init(|| uploaded));
        if is_lora_overlay {
            return Ok(cached);
        }
        self.lm_head.advise_archive_dontneed();
        let avail_bytes = match flm_stream::read_mem_available_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(error = %err, "read_mem_available_bytes unavailable; treating available memory as 0");
                0
            }
        };
        if matches!(residency, graph_weights::ExpertResidency::Static)
            || self.expert_store.is_none()
            || avail_bytes < MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES
        {
            let reclaimed_bytes = self.release_safetensors_page_cache();
            tracing::trace!(
                reclaimed_bytes,
                "released safetensors page cache after graph weight upload"
            );
        }
        if cached.word_embeddings().is_none()
            && avail_bytes >= MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES
        {
            self.word_embeddings.advise_willneed();
        }
        Ok(cached)
    }

    /// Release OS `RssFile` page-cache frames (`Advice::DontNeed`) across all distinct
    /// [`flm_safetensors::SafeTensors`] archives attached to this [`Model`], returning the total
    /// logical archive bytes advised (`L187.A`).
    #[must_use]
    pub fn release_safetensors_page_cache(&self) -> usize {
        let mut seen_ptrs: Vec<usize> = Vec::with_capacity(4);
        let mut reclaimed = 0usize;
        let mut advise_once = |st: &Arc<flm_safetensors::SafeTensors>| {
            let ptr = Arc::as_ptr(st) as usize;
            if seen_ptrs.contains(&ptr) {
                return;
            }
            seen_ptrs.push(ptr);
            let len = st.len();
            if len == 0 {
                return;
            }
            match st.advise_all(flm_safetensors::Advice::DontNeed) {
                Ok(()) => reclaimed = reclaimed.saturating_add(len),
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "SafeTensors advise_all(DontNeed) returned non-fatal status"
                    );
                }
            }
        };
        if let Some((st, _)) = self.lm_head.w_q.zero_copy_safetensors_range() {
            advise_once(st);
        }
        if let Some((st, _)) = self.word_embeddings.w_q.zero_copy_safetensors_range() {
            advise_once(st);
        }
        if let Some(ref store) = self.expert_store {
            advise_once(store.safetensors());
        }
        if let Some(ref deferred) = self.deferred_checkpoint_towers {
            advise_once(&deferred.safetensors);
        }
        if let Some(ref ext) = self.gemma4_ext
            && let Some(ref ple) = ext.per_layer_embed
        {
            if let Some((st, _)) = ple.embed_tokens_per_layer.w_q.zero_copy_safetensors_range() {
                advise_once(st);
            }
            if let Some((st, _)) = ple
                .per_layer_model_projection
                .w_q
                .zero_copy_safetensors_range()
            {
                advise_once(st);
            }
        }
        for layer in &self.layers {
            if let AttentionModule::Gqa(ref gqa) = layer.attention
                && let Some((st, _)) = gqa.o_proj.w_q.zero_copy_safetensors_range()
            {
                advise_once(st);
            }
            if let MlpModule::Dense(ref dense) = layer.mlp
                && let Some((st, _)) = dense.gate_proj.w_q.zero_copy_safetensors_range()
            {
                advise_once(st);
            }
        }
        reclaimed
    }

    /// Load a full `Model` from memory-mapped safetensors weights and architecture config.
    ///
    /// # Errors
    /// Returns an error if tensor loading, shapes, or quantization formats are invalid.
    pub fn load(
        context: Arc<dyn ComputeDevice>,
        config: &ModelConfig,
        safetensors: &Arc<flm_safetensors::SafeTensors>,
    ) -> flm_common::Result<Self> {
        crate::loader::load_model(context, config, safetensors)
    }

    /// Load a full `Model` directly from a directory containing `config.json` and
    /// `model.safetensors`.
    ///
    /// # Errors
    /// Returns an error if files are missing or weights cannot be parsed.
    pub fn from_dir(
        context: Arc<dyn ComputeDevice>,
        dir: impl AsRef<std::path::Path>,
    ) -> flm_common::Result<Self> {
        crate::loader::load_model_from_dir(context, dir)
    }

    /// Load a base `Model` directly from a directory without attaching prerouter or `LoRA` adapters.
    ///
    /// # Errors
    /// Returns an error if files are missing or weights cannot be parsed.
    pub fn from_dir_base(
        context: Arc<dyn ComputeDevice>,
        dir: impl AsRef<std::path::Path>,
    ) -> flm_common::Result<Self> {
        crate::loader::load_model_from_dir_base(context, dir)
    }

    /// Create a zero-initialized dummy model for testing and benchmarking without real weights.
    #[must_use]
    pub fn zeros(context: Arc<dyn ComputeDevice>, config: &ModelConfig) -> Self {
        crate::loader::make_dummy_model(context, config)
    }
}
