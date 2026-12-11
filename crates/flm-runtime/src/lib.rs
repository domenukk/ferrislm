#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
//! # Flm Runtime
//!
//! Layer 7 multi-session scheduling, GPU worker execution, and local backend implementation.
//!
//! `flm-runtime` manages:
//! - Dedicated OS worker thread running [`flm_engine::Engine`] synchronously.
//! - Bounded async channel boundary using [`tokio::sync::mpsc`] with zero `.await` in the decode loop.
//! - [`InferenceBackend`] seam and [`LocalBackend`] for on-device inference.
//! - Cancellable [`GenerationHandle`] whose drop triggers termination within at most one token boundary.
//! - Request admission queuing with `queue_pos` feedback and backpressure rejection.
//! - Multi-session registry managing KDA recurrent states and LRU eviction (`docs/design/serve.md` §16.4).
//! - 64-bit rolling hash prefix cache for prompt prefix reuse.
//! - Interleaved `RoundRobin` scheduling with token quanta and residency gating (§16.4.2).
//! - Tool-gap scheduling yielding execution slots during tool latency (§16.4.3).
//! - Tiered session state (Hot -> Warm bf16 -> Cold disk spill -> Evicted) (§16.4.4).
//! - Pressure and thermal response policies (§16.4.5).
//! - Telemetry stats emission at configured rate with zero host<->GPU synchronizations.
//! - Automatic GPU device loss recovery and engine re-initialization.

pub mod backend;
pub mod benchmark;
mod benchmark_engine;
pub mod checkpoint;
pub mod checkpoint_restore;
#[cfg(not(target_arch = "wasm32"))]
pub mod cluster_planner;
pub mod config;
pub mod context_compaction;
pub mod error;
#[cfg(not(target_arch = "wasm32"))]
pub mod failover_layer_range;
pub mod handle;
#[cfg(not(target_arch = "wasm32"))]
pub mod layer_range_placement;
pub mod lora;
pub mod memory_pressure;
pub mod p2p_shard;
pub mod prefix_cache;
pub mod pressure;
pub mod recovery;
#[cfg(not(target_arch = "wasm32"))]
pub mod remote_layer_range;
#[cfg(not(target_arch = "wasm32"))]
pub mod ring_stream;
pub mod runtime;
pub mod scheduler;
pub mod session;
pub mod stats;
pub mod telemetry;
pub mod tenant;
pub mod tenant_registry;
pub mod tier_scheduler;
pub mod tiered_state;
pub mod ttft_by_session;
pub mod types;
pub mod worker;

pub use backend::{
    InferenceBackend, LocalBackend, SubmittedSamplingDiagnostic,
    last_submitted_sampling_diagnostic, resolve_context_capacity, resolve_max_context_length,
};
pub use benchmark::{
    DEFAULT_RSS_BUDGET_BYTES, DEFAULT_VRAM_BUDGET_BYTES, ModelBenchmarkConfig, ModelBenchmarkEvent,
    ModelBenchmarkPhaseProgress, ModelBenchmarkPreset, ModelBenchmarkReport, PHASE_KEY_ATTENTION,
    PHASE_KEY_AWAIT_ROUTING_READBACK, PHASE_KEY_AWAIT_TOKEN_READBACK,
    PHASE_KEY_GPU_SUBMIT_AND_WAIT, PHASE_KEY_LM_HEAD, PHASE_KEY_MOE, PRESET_LONG_CONTEXT_STRESS,
    PRESET_QUICK_16_PROBE, PRESET_STANDARD_64_DECODE, PhaseBreakdownEntry,
    ResidencyAndMemoryReceipt, run_model_benchmark, run_model_benchmark_with_engine,
};
pub use checkpoint::{
    ContextCheckpoint, ContextCheckpointConfig, LayerCheckpointState,
    clear_all_session_ctx_checkpoints, clear_registry_ctx_checkpoints,
    get_scoped_session_ctx_checkpoints, get_session_ctx_checkpoints, load_checkpoint_from_disk,
    persist_checkpoint_to_disk, prefill_with_ctx_checkpoints, push_context_checkpoint,
    restore_and_prefill_from_divergence, select_checkpoint_at_or_before,
    store_scoped_session_ctx_checkpoints, store_session_ctx_checkpoints,
    take_scoped_session_ctx_checkpoints, take_session_ctx_checkpoints,
};
pub use config::{
    ANCHOR_SPILL_FILE_PREFIX, BYTES_PER_MIB, CHECKPOINT_JSON_FILE_EXT, COLD_SPILL_FILE_PREFIX,
    DEFAULT_CLIENT_SEND_TIMEOUT, DEFAULT_CONCURRENT_PREFILL_SLOTS,
    DEFAULT_CTX_CHECKPOINT_INTERVAL_TOKENS, DEFAULT_CTX_CHECKPOINTS,
    DEFAULT_INTERLEAVE_MAX_PROMPT_BYTES, DEFAULT_MAX_ACTIVE_PREFILL_SLOTS,
    DEFAULT_MAX_ANCHORS_PER_SESSION, DEFAULT_MAX_COLD_SESSIONS, DEFAULT_MAX_HOT_SESSIONS,
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_PREFIX_INDEX_ENTRIES, DEFAULT_MAX_QUEUE_DEPTH,
    DEFAULT_MAX_SESSIONS, DEFAULT_MAX_WARM_SESSIONS, DEFAULT_MIN_JACCARD_OVERLAP,
    DEFAULT_MIN_REUSED_TOKENS, DEFAULT_MODEL_NAME, DEFAULT_QUANTUM_TOKENS,
    DEFAULT_RESIDENCY_SAFETY_MARGIN, DEFAULT_SESSION_IDLE_TTL_SECS, DEFAULT_STATS_HZ,
    DEFAULT_TEMP_SPILL_DIR_NAME, ESTIMATED_SESSION_STATE_BYTES, ESTIMATED_WARM_STATE_BYTES,
    FNV_OFFSET_BASIS_64, FNV_PRIME_64, InterleaveAdmission, KDA_CONV_STATE_BYTES,
    KDA_RECURRENT_BYTES_PER_ELEM, KDA_RECURRENT_HEAD_DIM, KDA_RECURRENT_HEADS,
    KDA_RECURRENT_LAYERS, KDA_RECURRENT_STATE_BYTES, KDA_RECURRENT_WARM_BYTES,
    LOCAL_INTERLEAVE_QUANTUM_TOKENS, PressurePolicyConfig, RuntimeOptions, SESSION_SPILL_DIR_NAME,
    SPILL_FILE_EXT, Scheduling, StateTieringConfig, estimate_session_state_bytes_for_model,
    estimate_warm_state_bytes_for_model, kda_conv_state_bytes_for_spec,
    kda_recurrent_state_bytes_for_spec, slot_budget_from_mib,
};
pub use context_compaction::{
    DEFAULT_COMPACTION_CHUNK_TOKENS, SessionCompactionPlan, compact_session_by_chunks,
};
pub use error::{Result, RuntimeError};
#[doc(no_inline)]
pub use flm_common::{MemoryBudgetError, check_session_budget};
#[doc(no_inline)]
pub use flm_engine::prefill::chunked::{ActivePrefillCancelGuard, MAX_CANCELLATION_CHUNK_TOKENS};
#[doc(no_inline)]
pub use flm_stream::{DEFAULT_LOOKAHEAD_TOP_K, MoePrefetchStrategy, predict_lookahead_gate_top_k};
pub use handle::GenerationHandle;
pub use worker::prepare::{RenderedPromptDiagnostic, last_rendered_prompt_diagnostic};
/// Default graceful termination window (`200ms`) between `killpg(pgid, SIGTERM)` and `killpg(pgid, SIGKILL)` (`L90.C.1`).
pub const DEFAULT_PROCESS_GROUP_GRACE: std::time::Duration = std::time::Duration::from_millis(200);
#[doc(no_inline)]
pub use flm_engine::{
    CancellableParkOperation, ParkProgress, ParkResumePhase, ParkedEngineState, ResumeOutcome,
    SessionState,
};
#[doc(no_inline)]
pub use flm_model::ModelConfig;
pub use lora::{
    AdapterHotSwapManager, AdapterInfo, LoraActivation, LoraEvalScratch, LoraLowRankPair,
    LoraLowRankSpec, LoraPrefillChunk, LoraProjectionKind, LoraTurnBinding, MAX_STACK_LORA_RANK,
    RequestLoraAdapter, RequestLoraId, can_coalesce_adapter_sets,
    partition_into_isolated_adapter_batches,
};
pub use memory_pressure::{
    ANDROID_TRIM_MEMORY_BACKGROUND, ANDROID_TRIM_MEMORY_COMPLETE, ANDROID_TRIM_MEMORY_MODERATE,
    ANDROID_TRIM_MEMORY_RUNNING_CRITICAL, ANDROID_TRIM_MEMORY_RUNNING_LOW,
    ANDROID_TRIM_MEMORY_RUNNING_MODERATE, ANDROID_TRIM_MEMORY_UI_HIDDEN, MemoryTrimLevel,
    MemoryTrimReport, RuntimeMemoryController,
};
pub use prefix_cache::{
    AdapterId, AdapterIdentity, AdapterSetDigest, BoundPrefixCompatibilityKey, ConfigFingerprint,
    DEFAULT_KV_PAGE_FLOATS, EMPTY_ADAPTER_SET_DIGEST, HybridPrefixNode,
    KDA_CHECKPOINT_STRIDE_BLOCKS, KvPageBlock, KvSnapshotStore, LayerMask,
    MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES, MAX_TARGET_RESTORE_MS, OPFS_REUSABLE_CHUNK_BYTES,
    PREFIX_RELOAD_ALIGNMENT_BYTES, PREGEN_ANCHOR_FILE_EXT, PREGEN_ANCHOR_FILE_PREFIX,
    PersistedPregenAnchor, PersistentPregenAnchorStore, PrefixCache, PrefixCacheEntry,
    PrefixCacheError, PrefixEntryStorage, PrefixHash, PrefixIoBackend, PrefixMatchDecision,
    PrefixMatchOutcome, PrefixReloadStats, PregenAnchorResumeOutcome, RADIX_BLOCK_TOKENS,
    RadixEdgeKey, RadixKvCache, RadixNodeKey, RadixPrefixLease, RecurrentStateCheckpoint,
    ScaleMilli, WeightDigest, classify_prefix_match, common_prefix_length,
    compute_rolling_prefix_hashes, default_prefix_compatibility_key, first_divergence_index,
    load_persisted_pregen_anchor, persist_pregen_anchor_to_disk, reload_prefix_into_device_slice,
    resume_session_from_persisted_pregen_anchor, save_prefix_safetensors,
    stream_prefix_payload_chunks,
};
pub use pressure::{PressureTarget, max_allowed_concurrency};
pub use recovery::{drain_pending_commands, recreate_engine_default};
pub use runtime::{MIN_EVENT_QUEUE_CAPACITY, Runtime, TURN_ID_PREFIX, WORKER_THREAD_NAME};
pub use scheduler::{ChunkedPrefillPolicy, HardwareTier, QuantumPolicy, ResidencyGate};
pub use session::{
    AnchorSnapshot, ParentYieldGuard, ParkedModelSessions, SessionEntry, SessionRegistry,
    SessionRegistryYieldHandler, derive_max_sessions, derive_max_sessions_for_spec,
    session_memory_requirement_bytes, session_memory_requirement_for_spec,
};
pub use stats::StatsCollector;
pub use telemetry::{FlightEventKind, FlightRecorder, FlightRecorderEvent, FlightRecorderSnapshot};
pub use tenant::{Quota, QuotaError, TenantId, TenantRegistry, TenantScope, TenantStats};
pub use tier_scheduler::{
    CoalescedPrefillBatchPlan, DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS, DirectReplyShortcut,
    FinalTurnExecutionPlan, InitialAdmissionPlan, PackedPrefillSegment, PackedPrefillSuperChunk,
    PrefillBatchInput, SchedulerRuntimeSnapshot, SmartTierScheduler,
};
pub use tiered_state::{
    COLD_SPILL_ALIGNMENT_BYTES, COLD_SPILL_BINARY_MAGIC, ColdSpillStore, ForkCowMetrics,
    MmapColdSpillView, TieredSessionState, WarmStatePayload, ZeroCopyKdaLayerView,
};
pub use types::{
    BackendCaps, DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS, FinishReason, GenerateRequest,
    MemoryPressure, ModelInfo, PrefixCacheOptions, PrefixLookup, PrefixReuse, PrincipalScope,
    ResidencySignature, ReuseOutcome, RunPriority, SessionExecutionMode, SessionId, SessionTier,
    StatsFrame, ThermalState, TierCounts, TokenEvent, TtftBreakdown, Usage, YieldRequest,
};
pub use worker::{
    DecodeBatch, DecodeTelemetry, EosSuppressionError, InlineBatchArray, InterleavedPhase,
    KvSlotView, KvViewTable, MAX_DECODE_BATCH, MultiSessionDecodeBatchReport,
    MultiSessionDecodeSlot, PrefillAdmissionQueue, PrefillAdmissionStats, PrefillAdmissionTracker,
    QueuedPrefillTask, SmallVec, WorkerCommand, chunked_prefill_interleaved_decode_steps_count,
    execute_multi_session_decode_batch,
    prepare::{
        PROMPT_RENDER_COUNT, PROMPT_TOKENIZE_COUNT, RenderedPrompt,
        compute_message_boundary_indices_single_pass, render_prompt_once, resolve_divergence_role,
    },
    run_decode_loop,
    slice::{
        BatchCoalescingWindow, CoalescedWaveComparisonReport, CoalescedWaveExecutionReport,
        ContinuousBatchScheduler, DEFAULT_MOE_TOP_K, GATHER_QMM_SMALL_M_SHADER_NAME,
        KERNEL_CPU_MOE_REFERENCE, KERNEL_UNBOUND_SYNTHETIC, MAX_COALESCED_BATCH_M,
        MIN_COALESCED_BATCH_M, aborted_chunked_prefill_count, aborted_decode_count,
        coalesced_decode_rows_count, coalesced_decode_wave_count, prefill_tokens_executed_count,
        pruned_prefill_queue_count, reset_cancellation_telemetry,
    },
    staged_tools::{
        MAX_STAGED_REQUEST_TOOL_ENTRIES, ScopedRequestTools, StagedToolsKey,
        build_scoped_request_tools, compute_request_config_fingerprint,
        release_staged_request_tools, stage_request_tools_and_compute_fingerprint,
        stage_request_tools_with_key, staged_request_tools_len,
    },
    step_coalesced_decode_batch, suppress_first_step_eos, take_interleaved_timeline,
    yield_slot_gap_fills_count,
};
