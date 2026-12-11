//! Pure execution policy planner and device profile contract (`docs/design/target_model.md` §2.11).
//!
//! Maps a queried [`DeviceProfile`], canonical [`ModelSpec`], and [`SessionShape`]
//! to an immutable, total, side-effect-free [`ExecutionPolicy`].

use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};

use crate::{
    DType,
    error::{Error, Result},
    spec::{ModelSpec, QuantScheme, ResidencyPolicy, StreamOptions},
};
pub use crate::{
    memory_budget::{
        BudgetSource, ByteBudget, ByteSize, ConfigError, DEFAULT_EXPERT_CACHE_FRACTION, GIB_BYTES,
        HOST_RESERVE_WATERMARK_NUMERATOR, HOST_RESERVE_WATERMARK_SHIFT, KEY_EXPERT_CACHE_FRACTION,
        KEY_EXPERT_CACHE_MAX_BYTES, KEY_HOST_RESERVE_BYTES, KEY_IO_STAGING_BYTES,
        KEY_KV_CACHE_MAX_BYTES, KIB_BYTES, MAX_DERIVED_KV_CACHE_BYTES, MIB_BYTES,
        MIN_HOST_RESERVE_BYTES, MemoryBudget, MemoryBudgetSource, MemoryConfig,
        PRESSURE_RECOVERY_MS, UnitFraction, compute_profile_hash, default_host_reserve_bytes,
        derive_io_threads, derive_memory_budget,
    },
    plan::{
        ExecutionPlan, HOST_TIER_T0_MAX_BYTES, HOST_TIER_T0_REPRESENTATIVE_BYTES,
        HOST_TIER_T1_MAX_BYTES, HOST_TIER_T1_REPRESENTATIVE_BYTES, HOST_TIER_T2_MAX_BYTES,
        HOST_TIER_T2_REPRESENTATIVE_BYTES, HOST_TIER_T3_REPRESENTATIVE_BYTES, HostCapabilities,
        HostTier, max_required_single_buffer_bytes, max_single_kv_buffer_bytes_for_context,
        max_single_kv_buffer_bytes_per_token, min_nonzero_u64,
    },
    storage_probe::probe_storage_profile,
    types::SlotPinClass,
};
/// Default activation arena size per session in bytes (1 MiB, `docs/design/target_model.md` §2.11.3, `docs/design/numerics_and_quant.md` §6.7.2).
pub const DEFAULT_ACTIVATION_ARENA_BYTES: u64 = 1_048_576;
/// Default I/O worker thread count for streaming.
pub const DEFAULT_IO_THREADS: usize = 4;
/// Default host CPU core count in [`ComputeProfile`] (`8`, so `cores / 2 == DEFAULT_IO_THREADS`).
pub const DEFAULT_COMPUTE_CORES: usize = 8;
/// Default storage queue parallelism in [`StorageProfile`] (`4`).
pub const DEFAULT_STORAGE_PARALLELISM: usize = 4;
const fn default_compute_cores() -> usize {
    DEFAULT_COMPUTE_CORES
}
const fn default_storage_parallelism() -> usize {
    DEFAULT_STORAGE_PARALLELISM
}
/// Minimum assignable slot capacity under memory pressure (16 slots, `docs/design/target_model.md` §2.11.3, `docs/design/gpu_and_streaming.md` §7.8).
pub const MIN_SLOTS: usize = 16;
/// Default lookahead prefetch depth for streaming.
pub const DEFAULT_PREFETCH_DEPTH: usize = 1;
/// Smallest lookahead prefetch depth used while the device is not thermally critical: one layer of
/// lookahead is what lets `IoPool` overlap expert streaming with the current layer's GPU work.
pub const MIN_ACTIVE_PREFETCH_DEPTH: usize = 1;
/// Largest lookahead prefetch depth. Beyond four layers of lookahead the prefetched experts are
/// evicted before they are consumed on small slot pools, so deeper lookahead only wastes bandwidth.
pub const MAX_ACTIVE_PREFETCH_DEPTH: usize = 4;
/// Default number of tokens grouped per physical page block (16 tokens).
pub const DEFAULT_TOKENS_PER_PAGE: usize = 16;
/// Standard query crossover count between absorbed and standard MLA (170 queries, `docs/design/numerics_and_quant.md` §6.9.3).
pub const MLA_CROSSOVER_QUERY_COUNT: usize = 170;
/// Default speculative draft candidate count (K = 4).
pub const DEFAULT_SPECULATIVE_MAX_K: usize = 4;
/// Default speculative admission threshold for expert union ratio r (2.0, `docs/design/numerics_and_quant.md` §6.10.1).
pub const DEFAULT_SPECULATIVE_ADMISSION_THRESHOLD_R: f32 = 2.0;
/// Divisor of routed expert bytes required as unified memory staging headroom before preloading all experts into wired GPU buffers (`16` = 1/16th of total routed expert bytes, covering per-layer chunked upload before `Advice::DontNeed` releases the page cache).
pub const UNIFIED_PRELOAD_STAGING_HEADROOM_DIVISOR: u64 = 16;
/// Bit shift corresponding to [`UNIFIED_PRELOAD_STAGING_HEADROOM_DIVISOR`] (`16 == 1 << 4`).
pub const UNIFIED_PRELOAD_STAGING_HEADROOM_SHIFT: u32 = 4;
/// Numerator for available unified memory headroom allocated to zero-copy GPU `SlotPool` buffers (`3` = 75% of free unified memory wired to `SlotPool`, leaving 25% for OS `RssFile` page cache and `MemAvailable` watermark).
pub const UNIFIED_SLOT_HEADROOM_NUMERATOR: u64 = 3;

/// Denominator for available unified memory headroom allocated to zero-copy GPU `SlotPool` buffers (`4` = 75% `SlotPool` / 25% `RssFile` page cache).
pub const UNIFIED_SLOT_HEADROOM_DENOMINATOR: u64 = 4;

/// Bit shift corresponding to [`UNIFIED_SLOT_HEADROOM_DENOMINATOR`] (`4 == 1 << 2`).
pub const UNIFIED_SLOT_HEADROOM_SHIFT: u32 = 2;

/// Physical memory architecture of the target compute device (`docs/design/target_model.md` §2.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MemoryArchitecture {
    /// Dedicated device memory (VRAM) separate from host system RAM (e.g. discrete `PCIe` GPUs).
    #[default]
    Discrete,
    /// Unified physical memory shared between CPU, GPU, and OS file page cache (e.g. Apple Silicon, mobile `SoCs`).
    Unified,
}

/// Memory profile queried from the host and device environment (`docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct MemoryProfile {
    /// Total physical RAM on the system or device in bytes.
    pub total_ram_bytes: u64,
    /// Available host memory budget for model inference in bytes.
    pub available_budget_bytes: u64,
    /// Device-local GPU heap budget in bytes (`VK_EXT_memory_budget` or WebGPU arena permission).
    /// When `0`, defaults to `available_budget_bytes`.
    #[serde(default)]
    pub device_local_budget_bytes: u64,
    /// Current operating system memory pressure signal.
    pub pressure: MemoryPressure,
    /// Physical memory architecture (discrete VRAM vs unified CPU/GPU DRAM).
    #[serde(default)]
    pub architecture: MemoryArchitecture,
    /// Optional detailed reclaimable memory breakdown (`L115.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reclaimable_breakdown: Option<crate::sys_mem::ReclaimableMemoryBreakdown>,
}

impl MemoryProfile {
    /// Attach a [`crate::sys_mem::ReclaimableMemoryBreakdown`] to this memory profile (`L115.E.1`).
    #[must_use]
    pub const fn with_reclaimable_breakdown(
        mut self,
        breakdown: crate::sys_mem::ReclaimableMemoryBreakdown,
    ) -> Self {
        self.reclaimable_breakdown = Some(breakdown);
        self
    }

    /// Return the effective device-local heap budget (`device_local_budget_bytes` if non-zero, else `available_budget_bytes`).
    #[must_use]
    pub const fn effective_device_local_budget_bytes(&self) -> u64 {
        if self.device_local_budget_bytes > 0 {
            self.device_local_budget_bytes
        } else {
            self.available_budget_bytes
        }
    }
}

/// OS and host memory pressure classification (`docs/design/gpu_and_streaming.md` §7.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MemoryPressure {
    /// Normal operating memory conditions.
    #[default]
    Normal,
    /// Moderate memory pressure (e.g. `onTrimMemory(TRIM_MEMORY_RUNNING_MODERATE)`).
    Moderate,
    /// Critical memory pressure (e.g. `didReceiveMemoryWarning` on iOS).
    Critical,
}

/// Storage speed and latency profile queried at startup (`docs/design/gpu_and_streaming.md` §7.1).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StorageProfile {
    /// Measured sequential read throughput in bytes per second.
    pub sequential_read_bytes_per_sec: u64,
    /// Measured random read latency in nanoseconds.
    pub random_read_latency_nanos: u64,
    /// Measured or target I/O queue parallelism (`io_threads = clamp(storage.parallelism, 1, cores / 2)`).
    #[serde(default = "default_storage_parallelism")]
    pub parallelism: usize,
}

impl StorageProfile {
    /// Probe storage performance for a path, returning a measured or cached [`StorageProfile`].
    #[must_use]
    pub fn probe_path(path: &std::path::Path) -> Self {
        probe_storage_profile(path)
    }
}

impl Default for StorageProfile {
    fn default() -> Self {
        Self {
            sequential_read_bytes_per_sec: 3_000_000_000,
            random_read_latency_nanos: 15_000,
            parallelism: DEFAULT_STORAGE_PARALLELISM,
        }
    }
}

/// Compute device capabilities and arithmetic support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ComputeProfile {
    /// SIMD subgroup invocation size (e.g. 32 on Apple Silicon / `MoltenVK`).
    pub subgroup_size: u32,
    /// Whether subgroup arithmetic instructions (`subgroupAdd`, etc.) are supported.
    pub has_subgroup_arithmetic: bool,
    /// Whether 16-bit floating point storage buffers are supported.
    pub has_f16_storage: bool,
    /// Whether hardware cooperative matrix multiplication is supported.
    pub has_coop_matrix: bool,
    /// Host CPU logical core count (`docs/design/memory_budget_and_hot_path.md` §2.3).
    #[serde(default = "default_compute_cores")]
    pub cores: usize,
}

impl Default for ComputeProfile {
    fn default() -> Self {
        Self {
            subgroup_size: 32,
            has_subgroup_arithmetic: true,
            has_f16_storage: true,
            has_coop_matrix: false,
            cores: DEFAULT_COMPUTE_CORES,
        }
    }
}

/// Physical device resource limits.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceLimits {
    /// Maximum range of a storage buffer descriptor in bytes (`maxStorageBufferRange`).
    pub max_storage_buffer_range: u64,
    /// Maximum size of a buffer allocation in bytes (`maxBufferSize`).
    pub max_buffer_size: u64,
    /// Maximum workgroup invocations in a compute shader.
    pub max_compute_workgroup_invocations: u32,
    /// Maximum workgroup dimensions `[x, y, z]`.
    pub max_compute_workgroup_size: [u32; 3],
}

impl Default for DeviceLimits {
    fn default() -> Self {
        Self {
            max_storage_buffer_range: 1_073_741_824,
            max_buffer_size: 2_147_483_648,
            max_compute_workgroup_invocations: 1024,
            max_compute_workgroup_size: [1024, 1024, 64],
        }
    }
}

/// Thermal state and power envelope profile (`docs/design/gpu_and_streaming.md` §7.8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalProfile {
    /// Current thermal status.
    pub state: ThermalState,
    /// Sustained power envelope limit in watts, if reported.
    pub sustained_power_envelope_watts: Option<f32>,
    /// Burst power envelope limit in watts, if reported.
    pub burst_power_envelope_watts: Option<f32>,
}

impl Default for ThermalProfile {
    fn default() -> Self {
        Self {
            state: ThermalState::Nominal,
            sustained_power_envelope_watts: None,
            burst_power_envelope_watts: None,
        }
    }
}

/// Thermal state classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ThermalState {
    /// Nominal temperature and unrestricted clock rates.
    #[default]
    Nominal,
    /// Thermal throttling active: IO duty cycle and speculative prefetch must be reduced.
    Throttled,
    /// Critical thermal limit: minimal duty cycle to prevent thermal shutdown.
    Critical,
}

/// Everything the engine is allowed to know about the machine (`docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DeviceProfile {
    /// Host and device memory budget and pressure.
    pub memory: MemoryProfile,
    /// Storage speed and latency metrics.
    pub storage: StorageProfile,
    /// GPU / accelerator compute capabilities.
    pub compute: ComputeProfile,
    /// Device resource limits.
    pub limits: DeviceLimits,
    /// Thermal envelope and throttling status.
    pub thermal: ThermalProfile,
}

impl DeviceProfile {
    /// Evaluate pre-flight [`crate::resource_plan::Admission`] for a Track L74 job against this device profile.
    #[must_use]
    pub fn admit_job(
        &self,
        header: &crate::resource_plan::ArchiveHeaderSummary,
        model_spec: Option<&ModelSpec>,
        session_resident: bool,
        job: &crate::resource_plan::JobSpec,
        available_scratch_disk_bytes: u64,
    ) -> crate::resource_plan::Admission {
        crate::resource_plan::plan_and_admit_job(
            header,
            model_spec,
            session_resident,
            job,
            self,
            available_scratch_disk_bytes,
            crate::resource_plan::DEFAULT_JOB_HEADROOM_BYTES,
        )
    }
}

/// Execution shape of the active inference session (`docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionShape {
    /// Maximum context sequence length in tokens.
    pub max_context_tokens: usize,
    /// Current batch size (always 1 in decode).
    pub batch_size: usize,
    /// Number of concurrent active sessions.
    pub active_sessions: usize,
    /// Expected query count for the upcoming dispatch (1 for decode, K for speculative, N for prefill).
    pub expected_query_count: usize,
}

impl Default for SessionShape {
    fn default() -> Self {
        Self {
            max_context_tokens: 4096,
            batch_size: 1,
            active_sessions: 1,
            expected_query_count: 1,
        }
    }
}

impl SessionShape {
    /// Construct a [`SessionShape`] from a [`MemoryConfig`] (`L80.C.5`).
    #[must_use]
    pub fn from_memory_config(config: &MemoryConfig) -> Self {
        let active_sessions = config.sessions.unwrap_or(1);
        Self {
            active_sessions,
            ..Self::default()
        }
    }
}

/// Capacity allocation for expert LRU slots in memory (`docs/design/gpu_and_streaming.md` §7.2, `docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlotCapacity {
    /// Auto-detected slot capacity based on available memory headroom.
    Auto(usize),
    /// Explicit slot capacity specified by user or override.
    Explicit(NonZeroUsize),
    /// All routed experts resident in memory (zero SSD streaming IO).
    AllResident(usize),
}

impl SlotCapacity {
    /// Retrieve the effective integer slot capacity.
    #[must_use]
    pub const fn count(self) -> usize {
        match self {
            Self::Auto(n) | Self::AllResident(n) => n,
            Self::Explicit(n) => n.get(),
        }
    }
}

/// Memory page budget for paged KV / latent caches (`docs/design/gpu_and_streaming.md` §7.7, `docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageBudget {
    /// Dynamically sized based on actual sequence context and session count.
    Auto {
        /// Maximum physical pages allocated in the pool.
        max_pages: usize,
        /// Number of tokens per page block.
        tokens_per_page: usize,
    },
    /// Explicit fixed page count.
    Explicit {
        /// Total allocated physical pages.
        pages: usize,
        /// Number of tokens per page block.
        tokens_per_page: usize,
    },
}

impl PageBudget {
    /// Retrieve the maximum number of pages in this budget.
    #[must_use]
    pub const fn max_pages(&self) -> usize {
        match *self {
            Self::Auto { max_pages, .. } => max_pages,
            Self::Explicit { pages, .. } => pages,
        }
    }

    /// Retrieve the number of tokens stored per page.
    #[must_use]
    pub const fn tokens_per_page(&self) -> usize {
        match *self {
            Self::Auto {
                tokens_per_page, ..
            }
            | Self::Explicit {
                tokens_per_page, ..
            } => tokens_per_page,
        }
    }
}

/// Formulation of Multi-Head Latent Attention evaluation (`docs/design/numerics_and_quant.md` §6.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MlaForm {
    /// Absorbed decode attention: query is lifted into 512-dim latent space via `W_UK^T`,
    /// accumulated in latent space, and projected out via `W_UV` once per token (`docs/design/numerics_and_quant.md` §6.9.1).
    /// Used for M <= 170 queries (decode, speculative verify).
    #[default]
    Absorbed,
    /// Standard expanded K/V attention: cached latents are re-expanded before attending.
    /// Used for M > 170 queries (large prefill chunks).
    Standard,
}

impl MlaForm {
    /// Query count crossover threshold between Absorbed and Standard formulations (`docs/design/numerics_and_quant.md` §6.9.3).
    pub const CROSSOVER_QUERY_COUNT: usize = MLA_CROSSOVER_QUERY_COUNT;

    /// Select optimal MLA formulation dynamically from query token count M (`docs/design/numerics_and_quant.md` §6.9.3).
    #[must_use]
    pub const fn from_query_count(query_count: usize) -> Self {
        if query_count <= Self::CROSSOVER_QUERY_COUNT {
            Self::Absorbed
        } else {
            Self::Standard
        }
    }
}

/// Speculative decoding policy configuration (`docs/design/numerics_and_quant.md` §6.10, `docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum SpeculationPolicy {
    /// Speculative decoding disabled (default, zero extra work).
    #[default]
    Off,
    /// Speculative drafting enabled with max candidate tokens and admission threshold.
    Draft {
        /// Maximum candidate draft tokens verified per forward pass (K).
        max_k: NonZeroUsize,
        /// Maximum acceptable expert union ratio r before speculation is gated (`docs/design/numerics_and_quant.md` §6.10.1).
        admission_threshold_r: f32,
    },
}

/// Scale and zero-point storage layout for a [`WeightScheme`] (`docs/design/llama_cpp_parity.md` §3.2, `L137.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightScaleLayout {
    /// Affine 16-bit scale and zero-point pair per group (`f16` / `bf16` scale + zero, 4 bytes metadata).
    AffineScaleZero16,
    /// Shared 8-bit `E8M0` exponent per 32-element micro-block (`MXFP4`, 1 byte metadata).
    SharedE8M0,
    /// Per-block `f32` or `f16` scale factor (`Fp8E4m3`).
    BlockScale,
    /// Hierarchical 256-weight super-block (`f16 d`, `f16 dmin`, 12-byte packed 6-bit sub-block scales/mins).
    HierarchicalSuperBlock256,
    /// Single `f16` block scale paired with a 16-entry non-linear `i8` codebook (`IQ4_NL`).
    CodebookScaleF16,
    /// 256-weight super-block `f16 d` with 6-bit sub-block scales over the 16-entry non-linear codebook (`IQ4_XS`, `L148.A.1`).
    CodebookSuperBlock256,
}

/// Storage format scheme for model weights (`docs/design/numerics_and_quant.md` §6.11, `L137.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightScheme {
    /// MLX 4-bit affine quantization, default group size 64, bf16 scale and bias (4.5 bpw).
    Affine4 {
        /// Quantization group size.
        group: usize,
    },
    /// MLX 8-bit affine quantization, default group size 64, bf16/f16 scale and bias (8.5 bpw).
    Affine8 {
        /// Quantization group size.
        group: usize,
    },
    /// Microscaling FP4, group size 32, shared E8M0 exponent (4.25 bpw).
    Mxfp4,
    /// Block FP8 E4M3 for router and attention tensors.
    Fp8E4m3 {
        /// Block size.
        block: usize,
    },
    /// Plain unquantized weights (f16, bf16, f32).
    Plain,
    /// GPTQ 4-bit quantization.
    Gptq4 {
        /// Group size.
        group: usize,
        /// Whether `act_order` (`desc_act`) permutation is used.
        act_order: bool,
    },
    /// AWQ 4-bit quantization.
    Awq4 {
        /// Group size.
        group: usize,
    },
    /// Hierarchical 256-weight super-block quantization (`Q4_K`, `4.50 bpw`, `144` bytes / `256` weights).
    Q4K,
    /// Non-linear 4-bit Gaussian-quantile codebook quantization (`IQ4_NL`, `4.50 bpw`, `18` bytes / `32` weights).
    Iq4Nl,
    /// Hierarchical 256-weight 6-bit super-block (`Q6_K`, `6.5625 bpw`, `210` bytes / `256` weights, `L148.A.1`).
    Q6K,
    /// Hierarchical 256-weight 5-bit super-block (`Q5_K`, `5.50 bpw`, `176` bytes / `256` weights, `L148.A.1`).
    Q5K,
    /// Hierarchical 256-weight 3-bit super-block (`Q3_K`, `3.4375 bpw`, `110` bytes / `256` weights, `L148.A.1`).
    Q3K,
    /// Hierarchical 256-weight 2-bit super-block (`Q2_K`, `2.625 bpw`, `84` bytes / `256` weights, `L148.A.1`).
    Q2K,
    /// Non-linear 4-bit codebook 256-weight super-block with 6-bit sub-scales (`IQ4_XS`, `4.25 bpw`, `136` bytes / `256` weights, `L148.A.1`).
    Iq4Xs,
}

impl Default for WeightScheme {
    fn default() -> Self {
        Self::Affine4 { group: 64 }
    }
}

impl WeightScheme {
    /// Default 4-bit affine quantization scheme (group size 64).
    #[must_use]
    pub const fn affine4_default() -> Self {
        Self::Affine4 { group: 64 }
    }

    /// Default 8-bit affine quantization scheme (group size 64).
    #[must_use]
    pub const fn affine8_default() -> Self {
        Self::Affine8 { group: 64 }
    }

    /// Elements per `Q4_K` super-block (`256`).
    pub const Q4_K_BLOCK_ELEMS: usize = 256;
    /// Elements per K-quant / `IQ4_XS` super-block (`256`, `QK_K`, shared by `Q2_K`..`Q6_K` and `IQ4_XS`).
    pub const K_SUPER_BLOCK_ELEMS: usize = Self::Q4_K_BLOCK_ELEMS;
    /// Packed byte size of one `Q4_K` super-block (`144` bytes = `2 + 2 + 12 + 128`).
    pub const Q4_K_BYTES_PER_BLOCK: usize = 144;
    /// Packed byte size of one `Q6_K` super-block (`210` bytes = `128 ql + 64 qh + 16 i8 scales + 2 d`).
    pub const Q6_K_BYTES_PER_BLOCK: usize = 210;
    /// Packed byte size of one `Q5_K` super-block (`176` bytes = `2 d + 2 dmin + 12 scales + 32 qh + 128 qs`).
    pub const Q5_K_BYTES_PER_BLOCK: usize = 176;
    /// Packed byte size of one `Q3_K` super-block (`110` bytes = `32 hmask + 64 qs + 12 scales + 2 d`).
    pub const Q3_K_BYTES_PER_BLOCK: usize = 110;
    /// Packed byte size of one `Q2_K` super-block (`84` bytes = `16 scales + 64 qs + 2 d + 2 dmin`).
    pub const Q2_K_BYTES_PER_BLOCK: usize = 84;
    /// Packed byte size of one `IQ4_XS` super-block (`136` bytes = `2 d + 2 scales_h + 4 scales_l + 128 qs`).
    pub const IQ4_XS_BYTES_PER_BLOCK: usize = 136;
    /// Elements per `IQ4_NL` block (`32`).
    pub const IQ4_NL_BLOCK_ELEMS: usize = 32;
    /// Packed byte size of one `IQ4_NL` block (`18` bytes = `2 + 16`).
    pub const IQ4_NL_BYTES_PER_BLOCK: usize = 18;
    /// Elements per `MXFP4` micro-block (`32`).
    pub const MXFP4_BLOCK_ELEMS: usize = 32;
    /// Packed byte size of one `MXFP4` micro-block (`17` bytes = `16` nibbles + `1` E8M0 byte).
    pub const MXFP4_BYTES_PER_BLOCK: usize = 17;
    /// Metadata byte overhead per affine group (`4` bytes = `2`B scale + `2`B zero).
    pub const AFFINE_GROUP_META_BYTES: usize = 4;
    /// Bits per byte, used to derive storage bits per weight from block byte sizes.
    const BITS_PER_BYTE: usize = 8;

    /// Storage bits per weight of `Q4_K` (`144 B × 8 / 256`).
    pub const Q4_K_BITS_PER_WEIGHT: f64 = 4.5;
    /// Storage bits per weight of `Q6_K` (`210 B × 8 / 256`, `docs/design/llama_cpp_parity.md` §3.1).
    pub const Q6_K_BITS_PER_WEIGHT: f64 = 6.5625;
    /// Storage bits per weight of `Q5_K` (`176 B × 8 / 256`).
    pub const Q5_K_BITS_PER_WEIGHT: f64 = 5.5;
    /// Storage bits per weight of `Q3_K` (`110 B × 8 / 256`).
    pub const Q3_K_BITS_PER_WEIGHT: f64 = 3.4375;
    /// Storage bits per weight of `Q2_K` (`84 B × 8 / 256`).
    pub const Q2_K_BITS_PER_WEIGHT: f64 = 2.625;
    /// Storage bits per weight of `IQ4_XS` (`136 B × 8 / 256`).
    pub const IQ4_XS_BITS_PER_WEIGHT: f64 = 4.25;
    /// Storage bits per weight of `IQ4_NL` (`18 B × 8 / 32`).
    pub const IQ4_NL_BITS_PER_WEIGHT: f64 = 4.5;
    /// Storage bits per weight of `MXFP4` (`17 B × 8 / 32`).
    pub const MXFP4_BITS_PER_WEIGHT: f64 = 4.25;

    /// Canonical GPU compute kernel identifier required to execute this weight scheme (`docs/design/training_and_quant.md` §3.2).
    #[must_use]
    pub const fn required_kernel_id(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Affine4 { .. } => "qmv_4bit",
            Self::Affine8 { .. } => "qmv_affine8",
            Self::Mxfp4 => "qmv_mxfp4",
            Self::Fp8E4m3 { .. } => "qmv_fp8_e4m3",
            Self::Gptq4 { .. } => "qmv_gptq4",
            Self::Awq4 { .. } => "qmv_awq4",
            Self::Q4K => "qmv_q4_k",
            Self::Iq4Nl => "qmv_iq4_nl",
            Self::Q6K => "qmv_q6_k",
            Self::Q5K => "qmv_q5_k",
            Self::Q3K => "qmv_q3_k",
            Self::Q2K => "qmv_q2_k",
            Self::Iq4Xs => "qmv_iq4_xs",
        }
    }

    /// Number of scalar weight elements encoded in each quantization block or group (`L137.B.1`).
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Plain => 1,
            Self::Affine4 { group }
            | Self::Affine8 { group }
            | Self::Gptq4 { group, .. }
            | Self::Awq4 { group } => group,
            Self::Mxfp4 => Self::MXFP4_BLOCK_ELEMS,
            Self::Fp8E4m3 { block } => block,
            Self::Q4K => Self::Q4_K_BLOCK_ELEMS,
            Self::Iq4Nl => Self::IQ4_NL_BLOCK_ELEMS,
            Self::Q6K | Self::Q5K | Self::Q3K | Self::Q2K | Self::Iq4Xs => {
                Self::K_SUPER_BLOCK_ELEMS
            }
        }
    }

    /// Total serialized byte footprint (payload + scale/min metadata) per quantization block (`L137.B.1`).
    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        match self {
            Self::Plain => 2,
            Self::Affine4 { group } | Self::Awq4 { group } | Self::Gptq4 { group, .. } => {
                (group >> 1) + Self::AFFINE_GROUP_META_BYTES
            }
            Self::Affine8 { group } => group + Self::AFFINE_GROUP_META_BYTES,
            Self::Mxfp4 => Self::MXFP4_BYTES_PER_BLOCK,
            Self::Fp8E4m3 { block } => block + Self::AFFINE_GROUP_META_BYTES,
            Self::Q4K => Self::Q4_K_BYTES_PER_BLOCK,
            Self::Iq4Nl => Self::IQ4_NL_BYTES_PER_BLOCK,
            Self::Q6K => Self::Q6_K_BYTES_PER_BLOCK,
            Self::Q5K => Self::Q5_K_BYTES_PER_BLOCK,
            Self::Q3K => Self::Q3_K_BYTES_PER_BLOCK,
            Self::Q2K => Self::Q2_K_BYTES_PER_BLOCK,
            Self::Iq4Xs => Self::IQ4_XS_BYTES_PER_BLOCK,
        }
    }

    /// Storage bits per weight (`bytes_per_block × 8 / block_elems`) as used by memory fit planning (`L148.A.1`).
    ///
    /// Fixed-layout schemes return their named `*_BITS_PER_WEIGHT` constants (cross-checked against the
    /// block byte sizes at compile time); affine / FP8 schemes derive it from their group size.
    #[must_use]
    pub fn bits_per_weight(self) -> f64 {
        match self {
            Self::Plain => 16.0,
            Self::Affine4 { .. }
            | Self::Affine8 { .. }
            | Self::Gptq4 { .. }
            | Self::Awq4 { .. }
            | Self::Fp8E4m3 { .. } => {
                let total_bits = match u32::try_from(self.bytes_per_block() * Self::BITS_PER_BYTE) {
                    Ok(b) => f64::from(b),
                    Err(_err) => 0.0,
                };
                let elems = match u32::try_from(self.block_elems()) {
                    Ok(e) if e > 0 => f64::from(e),
                    _ => return 0.0,
                };
                total_bits / elems
            }
            Self::Mxfp4 => Self::MXFP4_BITS_PER_WEIGHT,
            Self::Q4K => Self::Q4_K_BITS_PER_WEIGHT,
            Self::Iq4Nl => Self::IQ4_NL_BITS_PER_WEIGHT,
            Self::Q6K => Self::Q6_K_BITS_PER_WEIGHT,
            Self::Q5K => Self::Q5_K_BITS_PER_WEIGHT,
            Self::Q3K => Self::Q3_K_BITS_PER_WEIGHT,
            Self::Q2K => Self::Q2_K_BITS_PER_WEIGHT,
            Self::Iq4Xs => Self::IQ4_XS_BITS_PER_WEIGHT,
        }
    }

    /// Scale and zero-point storage layout descriptor for this weight scheme (`L137.B.1`).
    #[must_use]
    pub const fn scale_layout(self) -> WeightScaleLayout {
        match self {
            Self::Plain | Self::Fp8E4m3 { .. } => WeightScaleLayout::BlockScale,
            Self::Affine4 { .. }
            | Self::Affine8 { .. }
            | Self::Gptq4 { .. }
            | Self::Awq4 { .. } => WeightScaleLayout::AffineScaleZero16,
            Self::Mxfp4 => WeightScaleLayout::SharedE8M0,
            Self::Q4K | Self::Q6K | Self::Q5K | Self::Q3K | Self::Q2K => {
                WeightScaleLayout::HierarchicalSuperBlock256
            }
            Self::Iq4Nl => WeightScaleLayout::CodebookScaleF16,
            Self::Iq4Xs => WeightScaleLayout::CodebookSuperBlock256,
        }
    }

    /// Canonical lossless conversion from [`QuantScheme`] (`L144.A.3`).
    #[must_use]
    pub const fn from_quant_scheme(scheme: QuantScheme) -> Self {
        match scheme {
            QuantScheme::Plain { .. } => Self::Plain,
            QuantScheme::Affine4Bit { group_size } => Self::Affine4 { group: group_size },
            QuantScheme::Affine8Bit { group_size } => Self::Affine8 { group: group_size },
            QuantScheme::Gptq4 {
                group_size,
                act_order,
            } => Self::Gptq4 {
                group: group_size,
                act_order,
            },
            QuantScheme::Awq4 { group_size } => Self::Awq4 { group: group_size },
            QuantScheme::Mxfp4 => Self::Mxfp4,
            QuantScheme::Fp8E4m3 { block_size } => Self::Fp8E4m3 { block: block_size },
            QuantScheme::Q4K => Self::Q4K,
            QuantScheme::Iq4Nl => Self::Iq4Nl,
            QuantScheme::Q6K => Self::Q6K,
            QuantScheme::Q5K => Self::Q5K,
            QuantScheme::Q3K => Self::Q3K,
            QuantScheme::Q2K => Self::Q2K,
            QuantScheme::Iq4Xs => Self::Iq4Xs,
        }
    }

    /// Canonical lossless conversion to [`QuantScheme`] with explicit unquantized data type (`L144.A.3`).
    #[must_use]
    pub const fn to_quant_scheme_with_dtype(self, plain_dtype: DType) -> QuantScheme {
        match self {
            Self::Plain => QuantScheme::Plain { dtype: plain_dtype },
            Self::Affine4 { group } => QuantScheme::Affine4Bit { group_size: group },
            Self::Affine8 { group } => QuantScheme::Affine8Bit { group_size: group },
            Self::Gptq4 { group, act_order } => QuantScheme::Gptq4 {
                group_size: group,
                act_order,
            },
            Self::Awq4 { group } => QuantScheme::Awq4 { group_size: group },
            Self::Mxfp4 => QuantScheme::Mxfp4,
            Self::Fp8E4m3 { block } => QuantScheme::Fp8E4m3 { block_size: block },
            Self::Q4K => QuantScheme::Q4K,
            Self::Iq4Nl => QuantScheme::Iq4Nl,
            Self::Q6K => QuantScheme::Q6K,
            Self::Q5K => QuantScheme::Q5K,
            Self::Q3K => QuantScheme::Q3K,
            Self::Q2K => QuantScheme::Q2K,
            Self::Iq4Xs => QuantScheme::Iq4Xs,
        }
    }
}

/// Compile-time proof that every named `*_BITS_PER_WEIGHT` constant equals `bytes_per_block × 8 / block_elems`.
const fn bits_per_weight_matches_block(scheme: WeightScheme, sixteenths: usize) -> bool {
    (scheme.bytes_per_block() * WeightScheme::BITS_PER_BYTE * 16)
        == sixteenths * scheme.block_elems()
}
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Q4K, 72));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Q6K, 105));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Q5K, 88));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Q3K, 55));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Q2K, 42));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Iq4Xs, 68));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Iq4Nl, 72));
const _: () = assert!(bits_per_weight_matches_block(WeightScheme::Mxfp4, 68));

impl From<QuantScheme> for WeightScheme {
    fn from(scheme: QuantScheme) -> Self {
        scheme.to_weight_scheme()
    }
}

impl From<WeightScheme> for QuantScheme {
    fn from(scheme: WeightScheme) -> Self {
        scheme.to_quant_scheme_with_dtype(DType::BF16)
    }
}

#[derive(Serialize, Deserialize)]
struct GroupPayload {
    #[serde(default = "default_group_size_64")]
    group: usize,
}

#[derive(Serialize, Deserialize)]
struct GptqPayload {
    #[serde(default = "default_group_size_64")]
    group: usize,
    #[serde(default)]
    act_order: bool,
}

#[derive(Serialize, Deserialize)]
struct BlockPayload {
    #[serde(default = "default_block_size_32")]
    block: usize,
}

impl Serialize for WeightScheme {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match *self {
            Self::Plain => serializer.serialize_str("plain"),
            Self::Affine4 { group: 64 } => serializer.serialize_str("affine4"),
            Self::Affine4 { group } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("affine4", &GroupPayload { group })?;
                map.end()
            }
            Self::Affine8 { group: 64 } => serializer.serialize_str("affine8"),
            Self::Affine8 { group } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("affine8", &GroupPayload { group })?;
                map.end()
            }
            Self::Gptq4 {
                group: 64,
                act_order: false,
            } => serializer.serialize_str("gptq4"),
            Self::Gptq4 { group, act_order } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("gptq4", &GptqPayload { group, act_order })?;
                map.end()
            }
            Self::Awq4 { group: 64 } => serializer.serialize_str("awq4"),
            Self::Awq4 { group } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("awq4", &GroupPayload { group })?;
                map.end()
            }
            Self::Mxfp4 => serializer.serialize_str("mxfp4"),
            Self::Fp8E4m3 { block: 32 } => serializer.serialize_str("fp8_e4m3"),
            Self::Fp8E4m3 { block } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("fp8_e4m3", &BlockPayload { block })?;
                map.end()
            }
            Self::Q4K => serializer.serialize_str("q4_k"),
            Self::Iq4Nl => serializer.serialize_str("iq4_nl"),
            Self::Q6K => serializer.serialize_str("q6_k"),
            Self::Q5K => serializer.serialize_str("q5_k"),
            Self::Q3K => serializer.serialize_str("q3_k"),
            Self::Q2K => serializer.serialize_str("q2_k"),
            Self::Iq4Xs => serializer.serialize_str("iq4_xs"),
        }
    }
}

struct SchemeVisitor;

impl<'de> serde::de::Visitor<'de> for SchemeVisitor {
    type Value = WeightScheme;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a weight scheme string or object")
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<WeightScheme, E>
    where
        E: serde::de::Error,
    {
        match value.to_ascii_lowercase().as_str() {
            "plain" | "f32" | "bf16" => Ok(WeightScheme::Plain),
            "affine4" | "int4" => Ok(WeightScheme::Affine4 { group: 64 }),
            "affine8" | "int8" => Ok(WeightScheme::Affine8 { group: 64 }),
            "gptq4" | "gptq" => Ok(WeightScheme::Gptq4 {
                group: 64,
                act_order: false,
            }),
            "awq4" | "awq" => Ok(WeightScheme::Awq4 { group: 64 }),
            "mxfp4" => Ok(WeightScheme::Mxfp4),
            "fp8_e4m3" | "fp8" => Ok(WeightScheme::Fp8E4m3 { block: 32 }),
            "q4_k" | "q4k" | "q4_k_m" => Ok(WeightScheme::Q4K),
            "iq4_nl" | "iq4nl" => Ok(WeightScheme::Iq4Nl),
            "q6_k" | "q6k" => Ok(WeightScheme::Q6K),
            "q5_k" | "q5k" => Ok(WeightScheme::Q5K),
            "q3_k" | "q3k" => Ok(WeightScheme::Q3K),
            "q2_k" | "q2k" => Ok(WeightScheme::Q2K),
            "iq4_xs" | "iq4xs" => Ok(WeightScheme::Iq4Xs),
            other => Err(E::custom(format!("unknown weight scheme: {other}"))),
        }
    }

    fn visit_map<M>(self, mut map: M) -> std::result::Result<WeightScheme, M::Error>
    where
        M: serde::de::MapAccess<'de>,
    {
        let key: String = map
            .next_key()?
            .ok_or_else(|| serde::de::Error::custom("expected weight scheme key in object"))?;
        match key.to_ascii_lowercase().as_str() {
            "plain" => Ok(WeightScheme::Plain),
            "affine4" | "int4" => {
                let p: GroupPayload = map.next_value()?;
                Ok(WeightScheme::Affine4 { group: p.group })
            }
            "affine8" | "int8" => {
                let p: GroupPayload = map.next_value()?;
                Ok(WeightScheme::Affine8 { group: p.group })
            }
            "gptq4" | "gptq" => {
                let p: GptqPayload = map.next_value()?;
                Ok(WeightScheme::Gptq4 {
                    group: p.group,
                    act_order: p.act_order,
                })
            }
            "awq4" | "awq" => {
                let p: GroupPayload = map.next_value()?;
                Ok(WeightScheme::Awq4 { group: p.group })
            }
            "mxfp4" => Ok(WeightScheme::Mxfp4),
            "fp8_e4m3" | "fp8" => {
                let p: BlockPayload = map.next_value()?;
                Ok(WeightScheme::Fp8E4m3 { block: p.block })
            }
            "q4_k" | "q4k" => Ok(WeightScheme::Q4K),
            "iq4_nl" | "iq4nl" => Ok(WeightScheme::Iq4Nl),
            "q6_k" | "q6k" => Ok(WeightScheme::Q6K),
            "q5_k" | "q5k" => Ok(WeightScheme::Q5K),
            "q3_k" | "q3k" => Ok(WeightScheme::Q3K),
            "q2_k" | "q2k" => Ok(WeightScheme::Q2K),
            "iq4_xs" | "iq4xs" => Ok(WeightScheme::Iq4Xs),
            other => Err(serde::de::Error::custom(format!(
                "unknown weight scheme key in object: {other}"
            ))),
        }
    }
}

impl<'de> Deserialize<'de> for WeightScheme {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(SchemeVisitor)
    }
}

const fn default_group_size_64() -> usize {
    64
}

const fn default_block_size_32() -> usize {
    32
}

/// Precision format for the cached Key/Value or latent activations (`docs/design/numerics_and_quant.md` §6.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KvPrecision {
    /// 32-bit single precision floating point (4 bytes per element).
    /// Default stays `F32` until parity tests permit a narrower cache (`docs/design/training_and_quant.md` §3.2).
    #[default]
    F32,
    /// 16-bit brain floating point (2 bytes per element).
    Bf16,
    /// 8-bit floating point E4M3 (1 byte per element).
    Fp8E4m3,
    /// Orthogonal Walsh-Hadamard rotated 4-bit Gaussian Lloyd-Max (`9` `u32` words = `36 B` per `64` elements, `Track L197`).
    WhtKv4,
}

impl KvPrecision {
    /// Scalar element byte size for byte-aligned formats; sub-byte formats (`WhtKv4`) must use [`Self::bytes_for_elements`].
    #[must_use]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
            Self::Fp8E4m3 | Self::WhtKv4 => 1,
        }
    }
}

/// Quantization and cache precision policy (`docs/design/numerics_and_quant.md` §6.11, `docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct QuantPolicy {
    /// Weight storage quantization scheme.
    pub weight: WeightScheme,
    /// KV latent cache precision format.
    pub kv: KvPrecision,
    /// Training-free `WHT-2bit` sparse KV page-selection policy (`Track L197`).
    #[serde(default)]
    pub sparse_kv: SparseKvPolicy,
}

/// Multi-session execution scheduling policy (`docs/design/serve.md` §16.4, `docs/design/target_model.md` §2.11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Scheduling {
    /// Single session exclusive GPU access.
    #[default]
    Exclusive,
    /// Fair round-robin time-slicing across concurrent sessions.
    RoundRobin,
}

/// Arithmetic feasibility floor representing minimum peak resident bytes (`docs/design/target_model.md` §2.11.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FeasibilityFloor {
    /// Minimum non-expert model weights resident in active memory (bytes).
    pub non_expert_resident_bytes: u64,
    /// Minimum working set expert slots: `MIN_SLOTS` * `BUNDLE_BYTES` (bytes).
    pub min_slots_bytes: u64,
    /// Fixed per-session KDA linear recurrent and conv state (bytes).
    pub recurrent_state_bytes: u64,
    /// Activation arena memory per session (bytes).
    pub activation_arena_bytes: u64,
    /// I/O staging buffers: `io_threads` * `BUNDLE_BYTES` (bytes).
    pub io_staging_bytes: u64,
    /// Total feasibility floor in bytes.
    pub total_floor_bytes: u64,
}

impl FeasibilityFloor {
    /// Bytes that must stay resident *besides* routed expert slots: non-expert weights,
    /// per-session recurrent state, the activation arena and I/O staging buffers.
    ///
    /// This is [`Self::total_floor_bytes`] minus [`Self::min_slots_bytes`], and it is the figure a
    /// caller must subtract from a memory budget *before* dividing by the expert stride to size a
    /// slot pool. Subtracting [`Self::total_floor_bytes`] instead would double-count
    /// [`Self::min_slots_bytes`]; subtracting nothing at all lets the slot pool claim the entire
    /// budget and leaves no room for the weights it is supposed to be routed against.
    #[must_use]
    pub const fn non_expert_reserve_bytes(&self) -> u64 {
        self.non_expert_resident_bytes
            .saturating_add(self.recurrent_state_bytes)
            .saturating_add(self.activation_arena_bytes)
            .saturating_add(self.io_staging_bytes)
    }

    /// Return the minimum expert slots required by this feasibility floor (`L80.C.4`, `L76.E.1`).
    #[must_use]
    pub fn min_slots(&self, bundle_bytes: usize) -> usize {
        if bundle_bytes == 0 {
            0
        } else {
            let bundle_u64 = (bundle_bytes as u64).max(1);
            match usize::try_from(self.min_slots_bytes.div_euclid(bundle_u64)) {
                Ok(val) => val,
                Err(_overflow) => MIN_SLOTS,
            }
        }
    }

    /// Check if the feasibility floor fits within the provided available memory budget.
    ///
    /// # Errors
    /// Returns [`Error::FeasibilityFloorExceeded`] if `available_bytes < total_floor_bytes`.
    pub const fn validate_budget(&self, available_bytes: u64) -> Result<()> {
        if available_bytes < self.total_floor_bytes {
            let shortfall_bytes = self.total_floor_bytes.saturating_sub(available_bytes);
            return Err(Error::FeasibilityFloorExceeded {
                required_bytes: self.total_floor_bytes,
                available_bytes,
                shortfall_bytes,
            });
        }
        Ok(())
    }
}

/// Complete execution policy governing inference scheduling and memory (`docs/design/target_model.md` §2.11.2, `docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPolicy {
    /// Weight residency policy (Resident or `StreamedExperts`).
    pub residency: ResidencyPolicy,
    /// Slot capacity for streamed expert weights.
    pub slots: SlotCapacity,
    /// Memory page budget for KV / latent cache.
    pub kv_pages: PageBudget,
    /// MLA evaluation formulation (Absorbed or Standard).
    pub attention: MlaForm,
    /// Speculative decoding policy.
    pub speculation: SpeculationPolicy,
    /// Quantization and cache precision policy.
    pub quant: QuantPolicy,
    /// Multi-session scheduling strategy.
    pub scheduling: Scheduling,
    /// Computed arithmetic feasibility floor.
    pub floor: FeasibilityFloor,
    /// Single-planner memory budget (`docs/design/memory_budget_and_hot_path.md` §1.2).
    pub memory_budget: MemoryBudget,
    /// Planned background I/O worker thread count (`clamp(storage.parallelism, 1, cores / 2)`).
    pub io_threads: usize,
}

impl ExecutionPolicy {
    /// Extract the [`StreamOptions`] derived by this policy without falling back to un-sized defaults.
    #[must_use]
    pub fn stream_options(&self) -> StreamOptions {
        match self.residency {
            ResidencyPolicy::StreamedExperts(ref opts) => opts.clone(),
            ResidencyPolicy::Resident => StreamOptions {
                slots: self.slots.count(),
                io_threads: self.io_threads,
                prefetch_depth: 0,
                prefill_whole_layer: true,
                prefill_layers: None,
                warm_on_start: true,
                pin_predicted: true,
                history_slots: false,
            },
        }
    }
}

mod policy_tail;
/// Sparse page-sketch and `WHT-KV4` rotated Gaussian KV cache policy (`Track L197`).
pub mod sparse_kv;
pub use policy_tail::*;
pub use sparse_kv::{
    DEFAULT_SPARSE_KV_ANCHOR_TOKENS, DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG,
    DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT, DEFAULT_SPARSE_KV_RECENT_WINDOW,
    DEFAULT_SPARSE_KV_SHARP_FAR_TOKENS, DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG,
    DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT, MIN_SPARSE_KV_PAGE_TOKENS,
    SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS, STR_SPARSE_CENTROID_ENABLED, STR_SPARSE_KV_AUTO,
    STR_SPARSE_KV_DISABLED, STR_SPARSE_KV_WHT_SKETCH_TOPK, SparseCentroidMode, SparseKvMode,
    SparseKvPolicy, WHT_BF16_ELEM_BYTES, WHT_KV4_BYTES_PER_SUPERBLOCK, WHT_KV4_SUBBLOCK_ELEMS,
    WHT_KV4_SUPERBLOCK_ELEMS, WHT_KV4_WORDS_PER_SUBBLOCK, WHT_KV4_WORDS_PER_SUPERBLOCK,
    WHT_SKETCH_BYTES_PER_SUPERBLOCK, WHT_SKETCH_HALF_SUPERBLOCK_WORDS, WHT_SKETCH_SUBBLOCK_ELEMS,
    WHT_SKETCH_SUPERBLOCK_ELEMS, WHT_SKETCH_WORDS_PER_SUBBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK,
    WHT_WORD_BYTES, mla_wht_kv4_bytes_per_token, wht_kv4_bytes_for_elements,
    wht_kv4_words_for_elements, wht_sketch_2bit_bytes_for_elements,
    wht_sketch_2bit_words_for_elements,
};
