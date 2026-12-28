//! Neural network building blocks: Normalization, `Linear`/`QuantLinear`, `LoRA`, `MLA`, `KDA`,
//! `MoE`, and `Prerouter`.

pub mod argmax_fast;
pub mod audio;
pub mod audio_mel;
pub mod audio_resampler;
pub mod audio_resampler_containers;
pub mod bindings;
pub mod dense_down_fused;
pub mod dense_mlp;
pub(crate) mod device_kernel_cache;
pub mod dflash;
pub mod dflash_depthwise;
pub mod dspark_selector;
pub mod encoder;
pub mod flung;
pub(crate) mod gpu_weight_cache;
pub mod gqa;
pub mod kda;
pub mod linear;
pub mod looped_core;
pub mod lora;
pub mod mhc;
pub mod mixer_stack;
pub mod mla;
pub mod moe;
pub mod mtp;
pub mod norm;
pub use flm_audio::pocket_tts;
pub mod prerouter;
pub mod qmv_fast;
pub(crate) mod qmv_fast_sg16;
pub mod recurrent;
pub mod sparse_kv;
pub mod vision;
pub mod vision_transformer;

pub(crate) use bindings::ComputeResultExt;
pub use bindings::{
    FusedLoraProjKernels, LoraBindings, MoeOperandBindings, ProjBindings, ProjDispatch,
    QuantProjBindings, QuantScaleBiasBindings, dim_to_f32, dim_to_f32_checked,
    is_bypass_record_qmv_plan, with_bypass_record_qmv_plan,
};
pub use dense_mlp::DenseMlp;
pub use dflash::{
    DEFAULT_CONF_MIN_CLASS_S, DEFAULT_CONF_MIN_RESIDENT, DEFAULT_DSPARK_SELECTOR_RANK,
    DEFAULT_DSPARK_TOP_CANDIDATES, DFlash2DepthwiseConv, DFlashArchitecture, DFlashConfig,
    DFlashSidecarModule, DSparkMarkovSelector, SharedTargetVocabView, truncate_block_by_confidence,
};
pub use encoder::{
    AttentionMaskMode, BidirectionalEncoderConfig, BidirectionalEncoderLayer,
    BidirectionalEncoderModel, ENCODER_L2_NORM_EPS, PoolingMode, SequenceClassifierHead,
    pool_and_normalize,
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch};
pub use gqa::{GqaAttention, GqaConfig, GqaKvCache, GqaProjections};
pub use kda::{KdaAttention, KdaConvState, KdaRecurrentState};
pub use linear::{Linear, QuantBuffer, QuantLinear, RepackedTiles};
pub use lora::{
    LoraActivation, LoraDelta, parse_invocation_tokens_str,
    parse_lora_activation_from_adapter_config_json, parse_lora_activation_from_gguf,
    parse_lora_activation_from_metadata, parse_lora_activation_from_safetensors,
    read_lora_activation_from_path,
};
pub use mla::{MlaAttention, MlaKvCache, MlaKvEntry, MlaKvPage, PAGE_TOKENS};
pub use moe::{ExpertBundle, MoeBlock};
pub use mtp::{
    DEFAULT_MTP_ROPE_THETA, MtpConfig, MtpFlavor, MtpModule, MtpState, MtpTensorNames,
    NativeMtpModule, NativeMtpScratch, NativeMtpState,
};
pub use norm::{FusedAddRmsNormBindings, RmsNorm};
pub use pocket_tts::{
    PocketTtsModel, encode_wav_pcm16_mono, quantize_pcm16_sample, quantize_pcm16_scaled,
};
pub use prerouter::{BatchedPrerouter, DeviceBatchedPrerouter, FeatureTopKMode, PrerouterHead};
pub use qmv_fast_sg16::{
    FastMoeRowClusterKernels, get_or_compile_moe_combine_residual_kernel,
    get_or_compile_moe_row_cluster_kernels,
};
pub use recurrent::{
    DEFAULT_MAMBA2_CONV_KERNEL, DEFAULT_MAMBA2_D_STATE, Mamba2LayerWeights, Mamba2SsdState,
    RecurrentLayerState, Rwkv7LayerWeights, Rwkv7State, build_recurrent_state_for_arch,
    build_recurrent_state_from_config_json,
};
pub use sparse_kv::{
    BOS_SINK_STRIP_TOKENS, CARTRIDGE_MAGIC, COLD_PAGE_ALIGNMENT_BYTES, COLD_PAGE_MAGIC,
    CartridgeArchLayout, CartridgeEligibilityError, CartridgeGlobalLayer, CartridgeGlobalPage,
    CartridgeMountReceipt, CartridgeSlicePlan, CartridgeSwaLayer, ColdPageBackend, ColdPageIoStats,
    ColdPageSlot, FlmKvCartridge, KvColdByteSourceReader, KvColdPageStore, MemoryColdPageStore,
    PageResidency, SealedSparsePage, SealedWhtKv4Page, SparseActiveSelection,
    SparseGqaDecodeConfig, SparseKvLayerKind, SparseKvPageIndex, SparseKvTelemetry,
    SparseMlaDecodeConfig, check_cartridge_eligibility, plan_cartridge_slice, strip_bos_sink_rows,
};

/// Arguments for recording a 2-step `LoRA` delta dispatch.
pub(crate) struct RecordLoraDeltaArgs<'a> {
    /// `gemv_lora_a` compute kernel handle.
    pub kernel_a: &'a dyn ComputeKernel,
    /// `gemv_lora_b_add` compute kernel handle.
    pub kernel_b_add: &'a dyn ComputeKernel,
    /// Input activation vector binding.
    pub in_x: &'a dyn Binding,
    /// `LoRA` A weight matrix binding.
    pub lora_a: &'a dyn Binding,
    /// `LoRA` B weight matrix binding.
    pub lora_b: &'a dyn Binding,
    /// Intermediate rank scratch buffer binding.
    pub lora_scratch: &'a dyn Binding,
    /// Output accumulator buffer binding.
    pub out_y: &'a dyn Binding,
    /// Input feature dimension.
    pub in_features: u32,
    /// Output feature dimension.
    pub out_features: u32,
    /// Low-rank bottleneck dimension.
    pub rank: u32,
    /// `LoRA` scaling multiplier.
    pub scale: f32,
}

/// Record a 2-step `LoRA` delta dispatch:
/// 1. $h = A \cdot x$ via `gemv_lora_a` (`Dispatch::new(rank, 1, 1)`)
/// 2. Compute barrier
/// 3. $y \mathrel{+}= \text{scale} \cdot (B \cdot h)$ via `gemv_lora_b_add` (`Dispatch::new(out_features.div_ceil(64), 1, 1)`)
/// 4. Compute barrier
pub(crate) fn record_lora_delta(
    cmd: &mut CommandStream,
    args: &RecordLoraDeltaArgs<'_>,
) -> flm_common::Result<()> {
    let params = flm_ops::kernels::GemvLoraParams {
        in_features: args.in_features,
        out_features: args.out_features,
        rank: args.rank,
        scale: args.scale,
    };
    let params_bytes = bytemuck::bytes_of(&params);

    cmd.dispatch_with(
        args.kernel_a,
        Dispatch::new(args.rank, 1, 1),
        &[args.in_x, args.lora_a, args.lora_scratch],
        params_bytes,
    )
    .compute()?;

    cmd.barrier_compute().compute()?;

    let b_workgroups = args
        .out_features
        .div_ceil(flm_ops::kernels::LORA_WORKGROUP_SIZE);
    cmd.dispatch_with(
        args.kernel_b_add,
        Dispatch::new(b_workgroups, 1, 1),
        &[args.lora_scratch, args.lora_b, args.out_y],
        params_bytes,
    )
    .compute()?;

    cmd.barrier_compute().compute()
}
