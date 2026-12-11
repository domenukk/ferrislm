#![doc = include_str!("../README.md")]

pub mod bench_stats;
pub mod cache;
pub mod clock;
pub mod config;
pub mod constants;
pub mod context_ledger;
pub mod deeplink;
pub mod dtype;
pub mod error;
pub mod event_loop;
pub mod hf_manifest;
pub mod host_os;
pub mod memory_budget;
pub mod model_card;
pub mod model_fitness;
pub mod parallel_scoped;
pub mod parallelism;
pub mod plan;
pub mod policy;
pub mod process_probe;
pub mod sampling;
pub mod sampling_policy;
pub mod shape;
pub mod spec;
pub mod storage_probe;
pub mod sys_mem;
pub mod telemetry;
pub mod tensor;
pub mod terminal;
pub mod types;

pub use clock::{Clock, Instant};
pub use config::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, DEFAULT_QUANT_MODE, DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K, DEFAULT_TOP_P, EosTokenConfig, GenerationConfig, QuantConfig,
};
pub use constants::{GIB, HARD_CEILING_BYTES, KIB, MIB};
pub use context_ledger::{
    ContextCapacity, ContextCapacityError, ContextCapacityUnavailable, ContextLedger, ContextZone,
    ContextZoneUsage, STR_CAPACITY_MODEL_NOT_ATTACHED, STR_CAPACITY_OVERFLOW_PREFIX,
    STR_CAPACITY_ZERO_WINDOW, STR_ZONE_ATTACHMENTS, STR_ZONE_CONVERSATION, STR_ZONE_SKILL_CATALOG,
    STR_ZONE_SYSTEM_PROMPT, STR_ZONE_TOOL_SCHEMAS, STR_ZONE_WORKSPACE_AND_MEMORIES,
    resolve_context_capacity, try_resolve_max_context_length,
};
pub use deeplink::{
    DEEPLINK_HOST_CHAT, DEEPLINK_HOST_OPEN, DEEPLINK_HOST_PRESET, DeepLinkError,
    FLM_DEEPLINK_PREFIX, FLM_DEEPLINK_SCHEME, FlmDeepLink, MAX_DEEPLINK_PRESET_ID_CHARS,
    MAX_DEEPLINK_PROMPT_CHARS, MAX_DEEPLINK_URI_BYTES, MAX_PATH_COMPONENT_BYTES, QUERY_KEY_FILE,
    QUERY_KEY_ID, QUERY_KEY_LINE, QUERY_KEY_PROMPT, parse_flm_deeplink,
};
pub use dtype::DType;
pub use error::{
    Error, PlanShortfallError, Result, STR_SHORTFALL_DEVICE_MEMORY, STR_SHORTFALL_MAX_BUFFER_SIZE,
    STR_SHORTFALL_MAX_STORAGE_BUFFER_BINDING, ShortfallKind,
};
pub use event_loop::{EventLoopYield, yield_to_event_loop};
#[cfg(unix)]
pub use host_os::UNIX_O_NOFOLLOW;
pub use host_os::{
    DarwinHostVmPageCounts, InProcessDiskSpaceBytes, InProcessMeminfoBytes,
    compute_darwin_host_vm_meminfo, probe_in_process_disk_space_bytes,
    probe_in_process_meminfo_bytes, probe_in_process_peak_rss_bytes,
};
pub use memory_budget::{MemoryBudgetError, check_session_budget};
pub use model_card::{
    DecodeSpeedMeasurement, ModelCard, ModelResidency, ModelSizeClass, TokenCount, WorkerFitness,
};
pub use model_fitness::{
    CLASS_S_STREAMED_MOE_RESIDENT_WEIGHT_BYTES, COMFORTABLE_FIT_UTILIZATION_DENOMINATOR,
    COMFORTABLE_FIT_UTILIZATION_NUMERATOR, DEFAULT_FITNESS_RAM_BUDGET_BYTES,
    FRONTIER_MODEL_WEIGHT_FLOOR_BYTES, FitnessVerdict, ModelFitness, evaluate_model_fitness,
    load_budget_bytes, load_budget_from,
};
pub use parallelism::{
    CpuThreadPool, CpuTopology, DEFAULT_MAX_SCOPED_THREADS, MAX_DEFAULT_COMPUTE_WORKERS,
    MAX_DEFAULT_GEMV_L3_DOMAINS, MAX_POOL_THREADS, Parallelism, SPIN_ITERS_BEFORE_PARK,
    StaticRowPartition, global_cpu_thread_pool, parallel_for_chunks, parallel_for_chunks_mut,
    parallel_for_range, parallel_map, parse_cpu_list, partition_rows, partition_rows_aligned,
    reconfigure_global_cpu_thread_pool, total_pool_threads_spawned,
};
pub use plan::{
    AttentionKind, ExecutionClass, ExecutionPlan, HOST_TIER_T0_MAX_BYTES,
    HOST_TIER_T0_REPRESENTATIVE_BYTES, HOST_TIER_T1_MAX_BYTES, HOST_TIER_T1_REPRESENTATIVE_BYTES,
    HOST_TIER_T2_MAX_BYTES, HOST_TIER_T2_REPRESENTATIVE_BYTES, HOST_TIER_T3_REPRESENTATIVE_BYTES,
    HostCapabilities, HostTier, LayerPlan, MlpKind, STR_ATTN_GQA, STR_ATTN_KDA, STR_ATTN_MAMBA2,
    STR_ATTN_MLA, STR_ATTN_RWKV7, STR_CLASS_DENSE, STR_CLASS_RESIDENT_MOE, STR_CLASS_STREAMED_MOE,
    STR_CLASS_TRAIN_LORA, STR_CODE_CLASS_D, STR_CODE_CLASS_R, STR_CODE_CLASS_S, STR_CODE_CLASS_T,
    STR_HOST_TIER_T0, STR_HOST_TIER_T1, STR_HOST_TIER_T2, STR_HOST_TIER_T3,
    build_device_profile_from_caps, build_device_profile_from_caps_with_total_ram,
    gqa_combined_kv_bytes_per_token, gqa_q4_combined_kv_bytes_per_token,
    gqa_q8_0_combined_kv_bytes_per_token, host_capabilities, max_required_single_binding_bytes,
    max_required_single_buffer_bytes, max_single_kv_buffer_bytes_for_context,
    max_single_kv_buffer_bytes_per_token, min_nonzero_u64,
};
pub use policy::{
    BudgetSource, ByteBudget, ByteSize, ComputeProfile, ConfigError,
    DEFAULT_ACTIVATION_ARENA_BYTES, DEFAULT_COMPUTE_CORES, DEFAULT_EXPERT_CACHE_FRACTION,
    DEFAULT_IO_THREADS, DEFAULT_SPARSE_KV_ANCHOR_TOKENS, DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG,
    DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT, DEFAULT_SPARSE_KV_RECENT_WINDOW,
    DEFAULT_SPARSE_KV_SHARP_FAR_TOKENS, DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG,
    DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT, DEFAULT_SPECULATIVE_ADMISSION_THRESHOLD_R,
    DEFAULT_SPECULATIVE_MAX_K, DEFAULT_STORAGE_PARALLELISM, DEFAULT_TOKENS_PER_PAGE, DeviceLimits,
    DeviceProfile, ExecutionPolicy, FeasibilityFloor, KvPrecision, MAX_ACTIVE_PREFETCH_DEPTH,
    MIN_ACTIVE_PREFETCH_DEPTH, MIN_HOST_RESERVE_BYTES, MIN_SLOTS, MIN_SPARSE_KV_PAGE_TOKENS,
    MLA_CROSSOVER_QUERY_COUNT, MemoryArchitecture, MemoryBudget, MemoryBudgetSource, MemoryConfig,
    MemoryPressure, MemoryProfile, MlaForm, PRESSURE_RECOVERY_MS, PageBudget, QuantPolicy,
    SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS, Scheduling, SessionShape, SlotCapacity,
    SparseCentroidMode, SparseKvMode, SparseKvPolicy, SpeculationPolicy, StorageProfile,
    ThermalProfile, ThermalState, UNIFIED_PRELOAD_STAGING_HEADROOM_DIVISOR,
    UNIFIED_PRELOAD_STAGING_HEADROOM_SHIFT, UNIFIED_SLOT_HEADROOM_DENOMINATOR,
    UNIFIED_SLOT_HEADROOM_NUMERATOR, UNIFIED_SLOT_HEADROOM_SHIFT, UnitFraction,
    WHT_KV4_BYTES_PER_SUPERBLOCK, WHT_KV4_SUBBLOCK_ELEMS, WHT_KV4_SUPERBLOCK_ELEMS,
    WHT_KV4_WORDS_PER_SUBBLOCK, WHT_KV4_WORDS_PER_SUPERBLOCK, WHT_SKETCH_BYTES_PER_SUPERBLOCK,
    WHT_SKETCH_HALF_SUPERBLOCK_WORDS, WHT_SKETCH_SUBBLOCK_ELEMS, WHT_SKETCH_SUPERBLOCK_ELEMS,
    WHT_SKETCH_WORDS_PER_SUBBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK, WeightScheme,
    compute_feasibility_floor, default_host_reserve_bytes, derive_io_threads, derive_memory_budget,
    mla_wht_kv4_bytes_per_token, plan_with_config, wht_kv4_bytes_for_elements,
    wht_kv4_words_for_elements, wht_sketch_2bit_bytes_for_elements,
    wht_sketch_2bit_words_for_elements,
};
pub use process_probe::{
    FileCacheResidency, HostSwapBytes, PageCacheState, ProcessMemorySnapshot,
    ProcessResourceCounters, evict_file_from_page_cache, probe_file_page_cache_residency,
    probe_host_swap_bytes, probe_process_disk_read_bytes, probe_process_memory_snapshot,
    probe_process_resource_counters,
};
pub use sampling::{
    DEFAULT_POLICY_REPETITION_PENALTY, DEFAULT_POLICY_TEMPERATURE, DEFAULT_POLICY_TOP_K,
    DEFAULT_POLICY_TOP_P, LogitSamplerPipeline, ModelSamplingDefaults, SamplerConfig,
    SamplingConfig, SamplingPolicy, SamplingRequestOverrides, SamplingRequestSource,
    SamplingStrategy,
};
pub use shape::{Shape, ShapeError};
pub use spec::{
    ARCH_BAILING, ARCH_DEEPSEEK_V3, ARCH_GEMMA, ARCH_GEMMA2, ARCH_LLAMA, ARCH_MIXTRAL, ARCH_PHI,
    ARCH_QWEN2, ARCH_QWEN3, ARCH_QWEN3_MOE, ARCH_QWEN35_MOE, ARCH_QWEN36_35B, ActKind, ArchId,
    ArchQuirks, AttentionSpec, BiasSlice, BundleView, CfgIdx, DEFAULT_HIDDEN_CLIP, DenseMlpSpec,
    Dims, ExpertBundleLayout, ExpertLayout, FIELD_ARCHITECTURES, FIELD_HEAD_DIM, FIELD_HIDDEN_ACT,
    FIELD_HIDDEN_SIZE, FIELD_INTERMEDIATE_SIZE, FIELD_MAX_POSITION_EMBEDDINGS, FIELD_MODEL_TYPE,
    FIELD_NUM_ATTENTION_HEADS, FIELD_NUM_HIDDEN_LAYERS, FIELD_NUM_KEY_VALUE_HEADS,
    FIELD_RMS_NORM_EPS, FIELD_TIE_WORD_EMBEDDINGS, FIELD_VOCAB_SIZE, GqaRopeMode, GqaSpec, KdaSpec,
    LayerBlockRef, Mamba2Spec, MlaSpec, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec,
    Projection, ProjectionBundleRef, QuantScheme, RawConfig, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, Rwkv7Spec, ScaleSlice, SharedExpertSpec,
    SigmoidGroupTopKSpec, SigmoidTopKSpec, SoftmaxTopKSpec, StreamOptions, WeightPart, WeightSlice,
};
pub mod psi_monitor;
pub use psi_monitor::{
    ANON_TARGET_POST_SHRINK_NUMERATOR, ANON_WATERMARK_NUMERATOR, AndroidVmPinError, BrowserNone,
    DEFAULT_BACKGROUND_SLOT_FLOOR, DarwinMemoryPressure, DecodeLoopSlotShrinker,
    LMKD_SIGKILL_NUMERATOR, LinuxPsi, MAX_ANDROID_VM_PIN_BYTES, PERCENT_DENOM,
    PSI_FULL_AVG10_TRIGGER_THRESHOLD, PSI_SOME_AVG10_TRIGGER_THRESHOLD, PressurePollSnapshot,
    PressureSource, ProbeAllocError, ProcSelfStatusMetrics, PsiMemoryMetrics,
    SlotPoolFitnessProbeReport, SlotPoolProbeAllocator, WindowsResourceNotification,
    check_android_vm_pin_guard, default_pressure_source, parse_proc_self_status_bytes,
    parse_psi_memory_bytes, poll_and_shrink_slot_pool_on_decode_step,
    poll_psi_and_proc_status_bytes, probe_fit_slot_pool_capacity,
};
pub use storage_probe::probe_storage_profile;
pub use sys_mem::{
    ReclaimableMemoryBreakdown, ReclaimableMemoryPool, SysMemInfo, detect_memory_pressure,
    parse_proc_meminfo, poll_android_psi_and_anon_swap, probe_host_memory,
    read_mem_available_bytes, read_mem_total_bytes, set_simulated_mem_available,
    simulated_mem_available,
};
pub use telemetry::{
    CANONICAL_MODELS, CanonicalModelEntry, DarwinVmStatBytes, HostSystemTelemetry,
    OsDiskSpaceBytes, OsMeminfoBytes, lookup_canonical_model, parse_darwin_vm_stat_output,
    parse_df_k_output, parse_proc_meminfo_output, probe_os_disk_space_bytes,
    probe_os_meminfo_bytes, probe_process_peak_rss_bytes,
};
pub use tensor::TensorDesc;
pub use terminal::{
    ParseTerminalEngineError, TERMUX_BIN_DIR, TERMUX_HOME_DIR, TERMUX_LIB_DIR, TERMUX_PREFIX_DIR,
    TERMUX_RUN_COMMAND_ACTION, TERMUX_RUN_COMMAND_SERVICE, TERMUX_TMP_DIR, TerminalEngineKind,
    TerminalKind,
};
pub use types::{
    ConfigFingerprint, ExpertCount, ExpertId, FNV_OFFSET_BASIS_64, FNV_PRIME_64, HeadCount,
    HeadIdx, LayerIdx, ModelFingerprintParams, ParseDigestError, SlotId, SlotPinClass, TokenId,
    WeightDigest, WindowSize,
};
pub mod blob_store;
pub mod resource_plan;
pub use flm_config::tiers;
pub use resource_plan::{
    ADAMW_MOMENT_WORDS_PER_PARAM, Admission, ArchiveHeaderSummary, BatteryStatus, ByteShortfall,
    DEFAULT_JOB_HEADROOM_BYTES, DEFAULT_QUANTIZE_ROW_BLOCK, DEFAULT_RESOURCE_SLACK_BYTES,
    DEFAULT_RESOURCE_SLACK_FRACTION, DevicePauseReason, DeviceStatusPolicy, DeviceStatusSnapshot,
    DistilJobParams, DistilPhase, F32_ELEM_BYTES, FinetuneJobParams, HEADER_PREFIX_LEN,
    HeaderByteReader, JobBudgetEnvelope, JobResourceLimits, JobSpec,
    MASTER_AND_GRAD_WORDS_PER_PARAM, MAX_PREFLIGHT_HEADER_BYTES, MIN_UNPLUGGED_BATTERY_PERCENT,
    PlanBreakdown, QuantizeJobParams, RamBudgetClass, RefusalReason, ResourcePlan,
    SAFETENSORS_HEADER_LEN_PREFIX_BYTES, SafetensorsHeaderPrefix, StepBoundaryDecision,
    TrainHeadJobParams, WRITER_STREAM_BUFFER_BYTES, plan_and_admit_job,
    plan_and_admit_job_for_class,
};
pub use tiers::{
    ActiveTierRoster, CloudProviderPreset, ModelSelector, ModelTierSlot, ModelUseCaseTag,
    RecommendedThinkingMode, SELECTOR_AUTO, SELECTOR_AUTO_PREFIX, SELECTOR_POLICY_CLOUD,
    SELECTOR_POLICY_CLOUD_DIRECT, SELECTOR_POLICY_LOCAL, SELECTOR_TIER_PREFIX,
    THINKING_BUDGET_DEEP_TOKENS, THINKING_BUDGET_LIGHT_TOKENS, THINKING_BUDGET_MAX_TOKENS,
    THINKING_BUDGET_NORMAL_TOKENS, THINKING_BUDGET_OFF_TOKENS, TIER_LARGE_CLOUD_STR,
    TIER_LARGE_STR, TIER_SMALL_CLOUD_STR, TIER_SMALL_STR, TIER_TINY_STR, TaskComplexity,
    TriageDecision, TriageParseError, TurnCloudPolicy, TurnRoutingDirective, TurnScheduleTrace,
    build_triage_retry_repair_prompt, parse_triage_decision_json,
};
