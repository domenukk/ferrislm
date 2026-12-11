#![doc = include_str!("../README.md")]
pub mod adaptive;
pub mod chunk_layout;
pub mod direct_io;
pub mod error;
pub mod eval;
pub mod hybrid_moe;
pub mod io;
pub mod meminfo;
pub mod multi_chunk_slots;
pub mod options;
pub mod prefetch;
pub mod prefetch_depth;
pub mod prefetch_plan;
pub mod residency;
pub mod residency_capacity;
pub mod residency_lut;
pub mod residency_partition;
pub mod residency_tickets;
pub mod residency_window;
pub mod slots;
pub mod slots_policy;
pub mod store;
pub mod store_naming;
pub mod streamer;
pub mod timeline_gate;
pub mod tuning;
pub mod types;

pub use direct_io::{
    AlignedPageBuffer, CoalescedShardRanges, DirectIoMode, DirectIoReader, PAGE_ALIGNMENT,
    ShardIdx, ShardSpan,
};
pub use error::{Result, StreamError};
#[cfg(not(target_arch = "wasm32"))]
pub use eval::create_aligned_synthetic_safetensors_fixture;
pub use eval::{
    ARCH_NAME_DIRECT_IO, ARCH_NAME_EXTERNAL_MEMORY_HOST, ARCH_NAME_STAGING_BUFFER,
    DEFAULT_IO_PROBE_BYTES, DirectIoVsMmapReport, ERR_WASM_HOST_IO_UNSUPPORTED,
    ExternalMemoryHostVerdict, HEADING_RUNTIME_BENCHMARK, HEADING_SUMMARY_VERDICT,
    IoMicrobenchmarkResult, LABEL_DRIVER_SUPPORTED, LABEL_MIN_IMPORTED_ALIGNMENT, LABEL_RATIONALE,
    LABEL_RECOMMENDED_ARCH, LABEL_REMOVES_UPLOAD_COPY, MIN_PAGE_ALIGNMENT_ARM64,
    MIN_PAGE_ALIGNMENT_X86_64, RATIONALE_VK26_EVALUATION, STATUS_NO, STATUS_NONE_UNSUPPORTED,
    STATUS_YES, SafetensorsAlignmentAudit, StreamingArchitecture, TITLE_REPORT, UNIT_BYTES,
    audit_offset_alignment, audit_safetensors_alignment, run_direct_io_vs_mmap_benchmark,
    run_host_io_microbenchmark,
};
pub use flm_common::{ExpertId, LayerIdx, SlotId};
pub use hybrid_moe::{
    Bf16ScaleBias, COLD_EXPERT_OUTPUT_UPLOAD_BYTES, COLD_EXPERT_OUTPUT_VECTOR_ELEMS,
    DEFAULT_ENABLE_CPU_COLD_EXPERT_QMV, DEFAULT_EWMA_ALPHA, DEFAULT_EWMA_PROMOTION_THRESHOLD,
    DEFAULT_HYBRID_GROUP_SIZE, DEFAULT_OP_OFFLOAD_MIN_BATCH_SIZE, EwmaPromotionTracker,
    FULL_SLOT_BUNDLE_UPLOAD_BYTES, HybridMoeDims, HybridMoeExecutionPolicy, HybridMoeLayerView,
    HybridMoeStepTelemetry, PROC_SELF_STATUS_PATH, VM_PIN_PREFIX,
    advise_unpinned_cold_expert_slice, compute_qmv_rows_slice, execute_cold_expert_bundle_cpu_qmv,
    execute_hybrid_moe_step, parse_proc_status_vm_pin_kb, read_proc_self_vm_pin_kb,
    record_hybrid_cold_miss_and_maybe_promote,
};
pub use io::{
    DEFAULT_IO_THREADS, ExpertSource, IoPool, PreadBundleCacheStats, WASM32_AVAIL_CACHE_DIVISOR,
    WASM32_MAX_BUNDLE_CACHE_BYTES, compute_bundle_cache_entries,
};
pub use meminfo::{
    BASELINE_FALLBACK_AVAILABLE_RAM_BYTES, BASELINE_FALLBACK_TOTAL_RAM_BYTES,
    ERR_WASM_MEMINFO_UNSUPPORTED, KIB_TO_BYTES, MEM_AVAILABLE_PREFIX, MEM_FREE_PREFIX,
    MEM_TOTAL_PREFIX, MIN_FREE_FLOOR_BYTES, MIN_SAFETY_WATERMARK_BYTES, MemAvailableProbe,
    PROC_MEMINFO_PATH, RAM_TIER_6GB_MIN_BYTES, RAM_TIER_8GB_MIN_BYTES, RAM_TIER_12GB_MIN_BYTES,
    RAM_TIER_16GB_MIN_BYTES, SAFETY_WATERMARK_DENOMINATOR, SAFETY_WATERMARK_NUMERATOR,
    WATERMARK_4GB_DEVICE_BYTES, WATERMARK_6GB_DEVICE_BYTES, WATERMARK_8GB_DEVICE_BYTES,
    WATERMARK_12GB_DEVICE_BYTES, WATERMARK_16GB_DEVICE_BYTES, android_mem_not_visible_bytes,
    detect_system_budget, free_floor_for_total_ram, parse_mem_available_bytes,
    parse_mem_free_bytes, parse_mem_total_bytes, read_free_floor_bytes, read_mem_available_bytes,
    read_mem_free_bytes, read_mem_total_bytes, read_safety_watermark_bytes, read_system_budget,
    safety_watermark_for_total_ram, set_simulated_mem_available, simulated_mem_available,
};
pub use options::{SlotSizingDecision, SlotSizingPolicy, StreamOptions};
pub use prefetch::{
    COMPACT_TOKEN_ROUTING_SUMMARY_BYTES, COMPACT_TOKEN_ROUTING_SUMMARY_LAYERS,
    COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K, DEFAULT_LOOKAHEAD_TOP_K, DEFAULT_ROUTING_TOP_K,
    LayerRoutingSummary, MAX_STACK_LAYER_EXPERTS, MoePrefetchStrategy, PendingLayerRepair,
    PrefetchCoordinator, STRATEGY_ALIAS_ASYNC_EARLY_GATE, STRATEGY_NAME_ASYNC_EARLY_GATE,
    STRATEGY_NAME_DISABLED, STRATEGY_NAME_LOOKAHEAD_GATE, StreamMode, TOKEN_ROUTING_SUMMARY_BYTES,
    TOKEN_ROUTING_SUMMARY_MOE_LAYERS, TokenRoutingSummary, WindowedCsrExpertPlan,
    predict_lookahead_gate_top_k,
};
pub use prefetch_depth::{PREFETCH_SLOT_RESERVE, PrefetchDepthController};
pub use residency::{
    AsmSlotTableCache, AsyncIoPool, DEFAULT_HOT_DECAY, DEFAULT_HOT_PIN_BONUS,
    DEFAULT_HOT_PREFILL_WINDOW, HotExpertConfig, HotExpertTracker, LayerSlotPartition,
    MAX_STICKY_SET_EXPERTS, Priority, Residency, ResidencyManager, SessionPinScope,
    StickyStageOutcome, StreamingMetrics, SubmitKind, Ticket, TicketId, next_global_ticket_id,
    should_use_unpartitioned_shared_cache,
};
pub use streamer::{
    DEFAULT_STAGING_RING_BUFFER_BYTES, ExternalMemoryStreamer, MappedGpuStagingRing, RangeToSlot,
    STAGING_RING_BUFFER_COUNT, StagingBatchMetrics, StagingRingMetrics, StreamingStrategy,
    UploadTransferItem,
};
pub use timeline_gate::{IoPoolCall, UploadTimelineGate};
pub use types::{IntoExpertId, IntoLayerIdx};

/// Alias for [`PrefetchCoordinator`] conforming to stream manager terminology (`L83.A.8`).
pub type StreamManager = PrefetchCoordinator;
pub use residency_lut::{
    ArcSwap, BitSet, DEVICE_LUT_MISS_BIT, DEVICE_LUT_SLOT_MASK, DecodeTelemetry, DenseExpertMap,
    DenseExpertSet, DeviceResidencyLut, MAX_EXPERTS_PER_LAYER,
};
pub use slots::{
    ChunkDispatch, DEFAULT_WEBGPU_CHUNK_BYTES, MultiChunkSlotPool, SlotLocation, SlotMemoryPolicy,
    SlotPlacementPolicy, SlotPool, SlotPoolTrait, SlotStorage, VulkanSlotPool, WebGpuSlotPool,
    max_single_arena_slots,
};
pub use store::{
    BUNDLE_BYTES, BiasSlice, BundleView, DEFAULT_EXPERT_BUNDLE_BIT_WIDTH, EXPERT_DOWN_B_BYTES,
    EXPERT_DOWN_B_OFFSET_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_S_OFFSET_BYTES,
    EXPERT_DOWN_W_BYTES, EXPERT_DOWN_W_OFFSET_WORDS, EXPERT_GATE_B_BYTES,
    EXPERT_GATE_B_OFFSET_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_S_OFFSET_BYTES,
    EXPERT_GATE_W_BYTES, EXPERT_GATE_W_OFFSET_WORDS, EXPERT_UP_B_BYTES, EXPERT_UP_B_OFFSET_BYTES,
    EXPERT_UP_S_BYTES, EXPERT_UP_S_OFFSET_BYTES, EXPERT_UP_W_BYTES, EXPERT_UP_W_OFFSET_WORDS,
    ExpertBundleRef, ExpertStore, LayerBlockRef, NamingScheme, Projection, ProjectionBundleRef,
    ScaleSlice, WeightPart, WeightSlice, bundle_bytes_for_dims, bundle_bytes_for_dims_and_bits,
    compute_bundle_integrity_hash,
};
pub use tuning::{
    AUTO_SLOT_SAFETY_HEADROOM_BYTES, DEFAULT_NON_LRU_BUDGET_BYTES, DEFAULT_PREFETCH_DEPTH,
    DEFAULT_SLOTS, EXPERT_BUNDLE_BYTES, HARD_CEILING_BYTES, MAX_PREFETCH_DEPTH, MAX_SLOTS,
    MIN_PREFETCH_DEPTH, MIN_SLOTS,
};
