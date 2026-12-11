//! Self-contained `qwen4exp` / Strata Latent Sparse MoE loader and runtime (`L189.A`, `L191.C`).
//!
//! Supports `Q3_K`/`IQ4_NL` & `NVFP4` packs, 3-gram PLE, Hyper-Connections, GDN, and QSA across
//! Desktop, Mobile, and `wasm32` Browser WebGPU + OPFS.

mod num;

/// Pack geometry, `model.json`, `native_experts.txt` v6, `index.txt` v3, `labels.bin`, and `scales/l*.f32`.
pub mod config;
/// Synthetic miniature `strata` pack fixture generator (`Q3_K` & `NVFP4`, `< 10 MiB`) for host and `wasm32`.
pub mod fixture;
/// End-to-end `StrataModel`, `StrataByteSources`, `StrataSessionState`, layer-major prefill, and zero-alloc decode.
pub mod forward;
/// Zero-mmap GGUF v3 header, metadata KV, and tensor descriptor parser.
pub mod gguf_header;
/// Vulkan / WebGPU compute accelerator (`qmv_kquant`, `strata_bf16_gemv`, `strata_nvfp4_gemv`).
pub mod gpu_accel;
/// Load-time shape-validated, zero-hash-lookup trunk tensor map.
pub mod layout;
/// Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B` `v3`/`v4`/`alesha_v3`).
pub mod loop_adapter;
/// `qwen4exp` (`Qwen 3.8 Flash Next`) `blk.{L}.nextn.*` sidecar / in-trunk MTP predictor and state.
pub mod mtp;
/// Layer-major batched prefill operators for GDN, QSA, Hyper-Connections, and Latent MoE.
pub mod ops_batch;
/// Gated `DeltaNet` (`GDN`) linear-attention operator and state.
pub mod ops_gdn;
/// Hyper-Connection (`hc_read` / `hc_write`) and Per-Layer Embedding (`ple_block`) operators.
pub mod ops_hc_ple;
/// Top-10 router, group-pruned `D`, parallel `Q3_K`/`NVFP4` experts `A`, pooled `U`, and shared expert.
pub mod ops_moe;
/// QSA indexed grouped-query attention, DSA Lightning Indexer, and partial `NeoX` M-RoPE.
pub mod ops_qsa;
/// 3-gram PLE row hashing (`compute_ngram_rows`) and bounded `pread` / `ByteSource` + LRU table reader.
pub mod ple;
/// Pre-layer-0 3-gram PLE row prefetcher and bounded hot dequantized row LRU (`< 1.5 MiB`).
pub mod ple_prefetch;
/// Sampling (`greedy`, `temperature`, `top_k`, `top_p`, `min_p`, penalties), `<tool_call>` parser, and RSS monitor.
pub mod sampling;
/// High-level `StrataEngine` and `StrataSession` orchestrating prefill, streaming decode, and chat formatting.
pub mod session;
/// Native layer-scoped `StrataPack` shard slicing (`strata_shard.json`, streaming GGUF/experts/`D`/`U`).
pub mod shard_slice;
/// Unified resident (`mmap`), mobile low-RAM (`pread` + `DontNeed` + double buffer), and `ByteSource` weight store.
pub mod storage;
/// Strata split BPE tokenizer loader and Qwen3.8 chat template formatter.
pub mod tokenizer;

pub use config::{
    StrataExpertFormat, StrataExpertsManifest, StrataGeometry, StrataIndexSummary,
    StrataLayerExpertSpec, StrataModelJson, StrataPleConfig, parse_colscale_inverses_from_map,
    parse_expert_labels, parse_native_experts_txt, parse_pack_index_txt, parse_skeleton_geometry,
};
#[cfg(not(target_arch = "wasm32"))]
pub use fixture::write_synthetic_strata_pack;
pub use fixture::{
    SyntheticStrataOptions, build_synthetic_strata_byte_sources, build_synthetic_strata_pack_files,
};
pub use forward::{
    StrataByteSources, StrataLatentDenseFormat, StrataModel, StrataModelOpenOptions,
    StrataPhoneClusterPlan, StrataPhoneShardAssignment, StrataSessionState,
    StrataShardActivationPacket, StrataStageProfile,
};
pub use gguf_header::{
    ByteSourceReader, GgufV3RawLayout, StrataGgufHeader, StrataGgufTensor, StrataGgufValue,
    TensorHeaderEntry, parse_gguf_v3_header, parse_gguf_v3_header_from_byte_source,
    parse_gguf_v3_raw_layout, parse_gguf_v3_raw_layout_from_byte_source,
};
pub use gpu_accel::{
    BatchedGemvShape, GemvShape, StrataGpuAccel, StrataGpuPolicy, StrataLmHeadSpec,
};
pub use loop_adapter::{
    CorePassRecurrentState, CrossPassMixerPassGates, CrossPassMixerStep, DELTA_RMS_MATCH_EPS,
    FILE_ALESHA_V3_MANIFEST, FILE_ALESHA_V3_WEIGHTS, FILE_LOOP_ADAPTER_MANIFEST,
    FILE_LOOP_ADAPTER_WEIGHTS, HcCrossPassMixerLayerWeights, HcWorkspaceEntryWeights,
    LoopAdapterActivation, LoopAdapterManifest, LoopAdapterScratch, LoopCdRef, LoopCdRmsMode,
    LowRankMatrix, MAX_LOOP_ADAPTER_PASSES, MIN_LOOP_ADAPTER_PASSES, MixerSource, OptionalLoraPair,
    SHatMode, StrataLoopAdapter, StrataLoopSessionState, WorkspaceEntryPassGates,
    WorkspaceEntryStep, apply_hc_cross_pass_mixer, apply_hc_workspace_entry, apply_loop_cd_hidden,
};
pub use mtp::{
    STRATA_MTP_SIDECAR_PREFIX, STRATA_MTP_SIDECAR_SUFFIX, StrataMtpHead, StrataMtpHeadReadout,
    StrataMtpState, StrataRangeStateSnapshot,
};
pub use ple::{PLE_TOKEN_NULL, StrataPleFormat, compute_ngram_rows};
pub use ple_prefetch::{
    DEFAULT_PLE_PREFETCH_MAX_ROWS, PlePrefetchStats, PleRowPrefetcher,
    compute_batch_ngram_rows_advancing, preview_batch_ngram_rows,
};
pub use shard_slice::{
    FILE_STRATA_SHARD_MANIFEST, GgufSliceSummary, STRATA_SHARD_MANIFEST_VERSION,
    StrataShardManifest, StrataShardSliceOptions, StrataShardSliceReceipt, parse_blk_layer_index,
    slice_gguf_v3_from_byte_source, slice_gguf_v3_stream,
};
#[cfg(not(target_arch = "wasm32"))]
pub use shard_slice::{
    StrataRemoteSliceSources, slice_local_strata_pack, slice_remote_strata_pack_from_sources,
};
pub use tokenizer::{
    CHATML_ENDOFTEXT, CHATML_IM_END, CHATML_IM_START, StrataChatMessage, StrataChatRole,
    StrataReasoningEffort, StrataTokenizer, THINK_CLOSE_TAG, THINK_OPEN_TAG, TOOL_CALL_CLOSE_TAG,
    TOOL_CALL_OPEN_TAG, format_strata_chat_prompt,
};
