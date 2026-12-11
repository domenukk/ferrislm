//! Closed-form residency and memory budget solver (`StrataFitPlan`) for `strata` Latent Sparse MoE
//! + `ple-fp8` checkpoints (`qwen4exp`, `L189.A`, `L191.C`).
//!
//! Covers both Desktop high-throughput full-resident execution (`ResidentFast`) and low-RAM
//! Android / constrained-host storage streaming (`LowRamStream`, peak `VmRSS <= 3.5 GiB` and
//! `RssAnon <= 1.2 GiB` on 8–12 GB mobile devices).

use flm_config::{GIB_BYTES, MIB_BYTES};
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_PREFILL_CHUNK, FIT_MIN_CONTEXT_LEN, FitStatus, PREFILL_CHUNK_CLASS_S_MID,
    PREFILL_CHUNK_MEDIUM_VRAM, default_host_reserve_bytes,
};
use crate::policy::{DeviceProfile, KvPrecision, MemoryArchitecture};

/// Minimum host headroom reserved above full-resident `skeleton + D/U + experts + session` before
/// auto-selecting [`StrataResidencyMode::ResidentFast`] (`8 GiB` cap on workstations).
pub const STRATA_RESIDENT_HEADROOM_BYTES: u64 = 8 * GIB_BYTES;
/// Divisor (`4` = `25%`) scaling automatic `ResidentFast` headroom on constrained-RAM devices
/// (e.g. 12 GB phones running a `~3.5 GiB` sliced Strata shard with `~7.4 GiB` available) while
/// preserving the `8 GiB` cap ([`STRATA_RESIDENT_HEADROOM_BYTES`]) on large workstations.
const STRATA_RESIDENT_HEADROOM_BUDGET_DIVISOR: u64 = 4;

/// Default PLE LRU row cache budget in [`StrataResidencyMode::ResidentFast`] (`64 MiB`).
pub const STRATA_PLE_CACHE_RESIDENT_BYTES: u64 = 64 * MIB_BYTES;

/// Default PLE LRU row cache budget in [`StrataResidencyMode::LowRamStream`] (`16 MiB`).
pub const STRATA_PLE_CACHE_LOWRAM_BYTES: u64 = 16 * MIB_BYTES;

/// Safety margin subtracted from device-local VRAM before sizing GPU hot weights (`768 MiB`).
pub const STRATA_GPU_VRAM_RESERVE_BYTES: u64 = 768 * MIB_BYTES;

/// Double-buffer factor (`2`) for overlapping next-layer skeleton `pread` with current-layer compute.
pub const STRATA_DOUBLE_BUFFER_SLOTS: u64 = 2;

/// Streamed LM head chunk size when `output.weight` is not held resident (`32 MiB`).
pub const STRATA_LM_HEAD_STREAM_CHUNK_BYTES: u64 = 32 * MIB_BYTES;

/// Fixed overhead covering tokenizer vocabulary/merges and per-thread quantization/SIMD scratch (`64 MiB`).
pub const STRATA_RUNTIME_WORKSPACE_BYTES: u64 = 64 * MIB_BYTES;

/// Default maximum bounded context length in [`StrataResidencyMode::LowRamStream`] (`4096` tokens).
pub const STRATA_LOWRAM_DEFAULT_CONTEXT_LEN: usize = 4_096;

/// Default maximum context length in [`StrataResidencyMode::ResidentFast`] when uncapped (`8192` tokens).
pub const STRATA_RESIDENT_DEFAULT_CONTEXT_LEN: usize = 8_192;

/// Minimum budget headroom required before keeping `output.weight` (`~675 MiB`) resident in
/// [`StrataResidencyMode::LowRamStream`] on Discrete VRAM (`512 MiB`).
const STRATA_RESIDENT_LM_HEAD_MARGIN_BYTES: u64 = 512 * MIB_BYTES;
/// Safety margin reserved above clean file-backed `mmap` of `output.weight` (`RssFile`, `0 B`
/// `RssAnon`) on Unified `LowRamStream` devices (`256 MiB`, `L195.C`).
pub const STRATA_CLEAN_LM_HEAD_SAFETY_MARGIN_BYTES: u64 = 256 * MIB_BYTES;
/// Safety headroom reserved above clean file-backed `mmap` of `latent_dense` in `LowRamStream` (`256 MiB`).
const STRATA_PINNED_DU_HEADROOM_BYTES: u64 = 256 * MIB_BYTES;
/// Minimum effective budget required to keep multi-hundred-MiB `latent_dense` mapped in `LowRamStream` (`3,480 MiB ≈ 3.40 GiB`).
pub const STRATA_ADAPTIVE_DU_MIN_BUDGET_BYTES: u64 = 3_480 * MIB_BYTES;
/// Minimum live `MemAvailable` required to keep multi-hundred-MiB `latent_dense` mapped in `LowRamStream` (`5,324 MiB ≈ 5.20 GiB`).
pub const STRATA_ADAPTIVE_DU_MIN_AVAIL_BYTES: u64 = 5_324 * MIB_BYTES;
/// Maximum total `VmRSS` ceiling when adaptive `LowRamStream` pins `latent_dense` on 12+ GB mobile devices (`4,198 MiB ≈ 4.10 GiB`).
pub const STRATA_ADAPTIVE_MOBILE_VMRSS_CAP_BYTES: u64 = 4_198 * MIB_BYTES;
/// Threshold separating miniature/small `latent_dense` sidecars from multi-hundred-MiB mobile archives (`256 MiB`).
const STRATA_LARGE_DU_ARCHIVE_BYTES: u64 = 256 * MIB_BYTES;

/// Bytes per `f32` scalar (`4`).
const F32_BYTES: u64 = 4;
/// Bytes per `f16` KV cache scalar (`2`).
const F16_BYTES: u64 = 2;
/// Key + Value pair count (`2`).
const KV_PAIR_FACTOR: u64 = 2;
/// Spare pooled-indexer slots (`2`: incomplete-block dead slot + alignment guard).
const INDEXER_SPARE_POOLED_ROWS: u64 = 2;
/// Bytes per `Q4_0` 32-element block (`18`).
const BLOCK_Q4_0_BYTES: u64 = 18;
/// Bytes per `Q8_0` 32-element block (`34`).
const BLOCK_Q8_0_BYTES: u64 = 34;
/// Elements per `Q4_0` / `Q8_0` block (`32`).
const Q_BLOCK_ELEMS: u64 = 32;
/// Context step-down ladder for Strata sessions, descending.
const STRATA_CONTEXT_LADDER: [usize; 7] = [
    32_768,
    16_384,
    8_192,
    4_096,
    2_048,
    1_024,
    FIT_MIN_CONTEXT_LEN,
];
/// Default target ceiling for mobile `LowRamStream` working set (`3.5 GiB = 3,584 MiB`).
pub const STRATA_MOBILE_TARGET_VMRSS_CAP_BYTES: u64 = 3_584 * MIB_BYTES;
/// Budget threshold (`4 GiB`) below or at which Unified devices (`wasm32` / sub-4 GiB tabs) use the 1/8th GPU hot-weight cap.
const STRATA_UNIFIED_SMALL_BUDGET_CEILING_BYTES: u64 = 4 * GIB_BYTES;
/// Divisor (`8`) bounding Unified GPU hot weights on `wasm32` or `<= 4 GiB` budgets (`min(budget / 8, 192 MiB)`).
const STRATA_UNIFIED_WASM_DIVISOR: u64 = 8;
/// Maximum Unified GPU hot-weight budget on `wasm32` or `<= 4 GiB` budgets (`192 MiB`).
pub const STRATA_UNIFIED_WASM_MAX_GPU_BYTES: u64 = 192 * MIB_BYTES;
/// Divisor (`32`) bounding Unified GPU hot weights on native `> 4 GiB` UMA hosts (`min(budget / 32, 128 MiB)`).
const STRATA_UNIFIED_NATIVE_DIVISOR: u64 = 32;
/// Maximum Unified GPU hot-weight budget on native `> 4 GiB` UMA hosts such as 12 GB Android `Mali-G710` (`128 MiB`).
pub const STRATA_UNIFIED_NATIVE_MAX_GPU_BYTES: u64 = 128 * MIB_BYTES;
/// Environment variable enabling an explicit sharded Unified GPU hot-weight ceiling in MiB (`Track L199.A`).
pub const STRATA_SHARD_GPU_BUDGET_MIB_ENV: &str = "FLM_STRATA_GPU_BUDGET_MIB";
/// Hard upper bound (`4 GiB`) for an explicit sharded Unified GPU hot-weight budget override (`Track L199.A`).
pub const STRATA_SHARD_UNIFIED_MAX_GPU_BYTES: u64 = 4 * GIB_BYTES;
/// Minimum accepted MiB value (`1 MiB`) for [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`].
const STRATA_SHARD_GPU_BUDGET_MIN_MIB: u64 = 1;
/// ASCII prefix marking negative integer strings in [`parse_strata_unified_gpu_budget_override_mib`].
const NEGATIVE_SIGN_PREFIX: char = '-';
/// Step-down ladder rungs for tight Unified GPU hot-weight budgets (`64 MiB`, `32 MiB`, `16 MiB`).
const STRATA_UNIFIED_GPU_FALLBACK_STEPS: [u64; 3] =
    [64 * MIB_BYTES, 32 * MIB_BYTES, 16 * MIB_BYTES];

/// Residency execution strategy for `strata` Latent Sparse MoE packs (`L189.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrataResidencyMode {
    /// Automatically choose [`Self::ResidentFast`] when `skeleton + D/U + experts + session + 8 GiB`
    /// fits inside available RAM, otherwise [`Self::LowRamStream`].
    #[default]
    Auto,
    /// Desktop high-throughput residency: mmap + warm `model-skeleton.gguf`, `latent_dense`, and
    /// `experts.bin`, upload hot weights to GPU VRAM when beneficial, and `pread` `ple-fp8.gguf`
    /// through a 64 MiB LRU row cache.
    ResidentFast,
    /// Mobile / constrained-RAM streaming: reuse fixed double-buffered staging arenas with `pread`
    /// and page-cache release (`Advice::DontNeed`) across `model-skeleton.gguf`, active `D`/`U`
    /// groups, top-`K` routed experts, and `16` PLE rows per token.
    LowRamStream,
}

/// Resolved non-`Auto` residency tier produced by [`StrataFitPlan::solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedStrataResidency {
    /// Full RAM/GPU resident trunk, latent `D`/`U`, and routed experts; streamed `ple-fp8.gguf`.
    ResidentFast,
    /// Bounded low-RAM streaming across all weight archives with page-cache release.
    LowRamStream,
}

/// Latent `D`/`U` projection precision choice (`L189.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StrataDuChoice {
    /// Choose `Q8` in [`ResolvedStrataResidency::ResidentFast`] and `Q4` in [`ResolvedStrataResidency::LowRamStream`]
    /// when available, falling back to whichever archive exists in the pack.
    #[default]
    Auto,
    /// `latent_dense_q8.bin` (`Q8_0`, 34 B per 32 elements).
    Q8,
    /// `latent_dense_q4.bin` (`Q4_0`, 18 B per 32 elements).
    Q4,
}

/// Geometry and archive byte dimensions of a `strata` Latent Sparse MoE pack for [`StrataFitPlan::solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StrataPackSizing {
    /// Byte size of `model-skeleton.gguf`.
    pub skeleton_bytes: u64,
    /// Largest single layer's contiguous byte span inside `model-skeleton.gguf` (e.g. `blk.1` with PLE).
    pub max_layer_skeleton_bytes: u64,
    /// Byte size of `output.weight` (`[H, vocab]`).
    pub lm_head_bytes: u64,
    /// Byte size of `latent_dense_q8.bin` if present (`0` when absent).
    pub latent_dense_q8_bytes: u64,
    /// Byte size of `latent_dense_q4.bin` if present (`0` when absent).
    pub latent_dense_q4_bytes: u64,
    /// Byte size of `experts.bin`.
    pub experts_bytes: u64,
    /// Maximum single routed expert blob size in bytes.
    pub max_expert_blob_bytes: u64,
    /// Byte size of `ple-fp8.gguf` (always streamed via `pread`, never loaded whole into RAM).
    pub ple_table_bytes: u64,
    /// Total trunk layers (`48`).
    pub num_layers: usize,
    /// Gated `DeltaNet` recurrent layers (`36`).
    pub num_gdn_layers: usize,
    /// QSA full indexed-attention layers (`12`).
    pub num_qsa_layers: usize,
    /// Trunk hidden width `H` (`2560`).
    pub hidden_dim: usize,
    /// Latent expert input/output width `ELL` (`1792` for 145B, `1280` for 120B).
    pub latent_dim: usize,
    /// Latent projection groups per layer `G` (`8`).
    pub num_groups: usize,
    /// Routed experts activated per token `K` (`10`).
    pub top_k: usize,
    /// Hyper-connection residual stream count `hc` (`4`).
    pub hc_count: usize,
    /// GDN state dimension `S` (`128`).
    pub ssm_state_size: usize,
    /// GDN value head count `h_v` (`48`).
    pub ssm_v_heads: usize,
    /// GDN depthwise conv channel count `C` (`10240`).
    pub ssm_conv_channels: usize,
    /// GDN depthwise conv kernel width `d_conv` (`4`).
    pub ssm_d_conv: usize,
    /// QSA KV head count (`2`).
    pub qsa_kv_heads: usize,
    /// QSA head dimension (`256`).
    pub qsa_head_dim: usize,
    /// Lightning indexer key dimension (`128`).
    pub idx_key_dim: usize,
    /// Lightning indexer compression ratio `r` (`4`).
    pub idx_block: usize,
    /// PLE dilated convolution history row count (`(conv_kernel - 1) * ngram_size = 9`).
    pub ple_hist_rows: usize,
}

impl StrataPackSizing {
    /// Persistent GDN recurrent + conv state bytes across all `num_gdn_layers` (`f32`).
    #[must_use]
    pub const fn gdn_state_bytes(&self) -> u64 {
        let s = self.ssm_state_size as u64;
        let hv = self.ssm_v_heads as u64;
        let rec = s.saturating_mul(hv).saturating_mul(s);
        let conv_hist = (self.ssm_d_conv.saturating_sub(1)) as u64;
        let conv = (self.ssm_conv_channels as u64).saturating_mul(conv_hist);
        (self.num_gdn_layers as u64)
            .saturating_mul(rec.saturating_add(conv))
            .saturating_mul(F32_BYTES)
    }

    /// Persistent PLE history bytes (`ple_hist_rows * hc * H * 4 B`).
    #[must_use]
    pub const fn ple_state_bytes(&self) -> u64 {
        (self.ple_hist_rows as u64)
            .saturating_mul(self.hc_count as u64)
            .saturating_mul(self.hidden_dim as u64)
            .saturating_mul(F32_BYTES)
    }

    /// QSA `f16` KV cache + `f32` pooled Lightning Indexer key cache + RoPE table bytes for `context_len`.
    #[must_use]
    pub const fn qsa_state_bytes(&self, context_len: usize) -> u64 {
        let ctx = context_len as u64;
        let per_layer_kv = ctx
            .saturating_mul(self.qsa_kv_heads as u64)
            .saturating_mul(self.qsa_head_dim as u64)
            .saturating_mul(KV_PAIR_FACTOR)
            .saturating_mul(F16_BYTES);
        let block = if self.idx_block > 0 {
            self.idx_block as u64
        } else {
            1
        };
        let pooled_rows = ctx
            .div_euclid(block)
            .saturating_add(INDEXER_SPARE_POOLED_ROWS);
        let tail_rows = block;
        let per_layer_idx = pooled_rows
            .saturating_add(tail_rows)
            .saturating_mul(self.idx_key_dim as u64)
            .saturating_mul(F32_BYTES);
        (self.num_qsa_layers as u64).saturating_mul(per_layer_kv.saturating_add(per_layer_idx))
    }

    /// Total per-session state bytes (`GDN + PLE + QSA`) at `context_len`.
    #[must_use]
    pub const fn session_state_bytes(&self, context_len: usize) -> u64 {
        self.gdn_state_bytes()
            .saturating_add(self.ple_state_bytes())
            .saturating_add(self.qsa_state_bytes(context_len))
    }

    /// Single-layer `D + U` byte count for `du_choice` (`StrataDuChoice::Q8` or `Q4`).
    #[must_use]
    pub const fn single_layer_du_bytes(&self, use_q4: bool) -> u64 {
        let block_bytes = if use_q4 {
            BLOCK_Q4_0_BYTES
        } else {
            BLOCK_Q8_0_BYTES
        };
        let groups = self.num_groups as u64;
        let h = self.hidden_dim as u64;
        let ell = self.latent_dim as u64;
        let d_bytes = groups
            .saturating_mul(ell)
            .saturating_mul(h.div_euclid(Q_BLOCK_ELEMS))
            .saturating_mul(block_bytes);
        let u_bytes = groups
            .saturating_mul(h)
            .saturating_mul(ell.div_euclid(Q_BLOCK_ELEMS))
            .saturating_mul(block_bytes);
        d_bytes.saturating_add(u_bytes)
    }

    /// Staging buffer size for reading `top_k` routed expert blobs in a single layer.
    #[must_use]
    pub const fn active_layer_experts_bytes(&self) -> u64 {
        (self.top_k as u64).saturating_mul(self.max_expert_blob_bytes)
    }
}

/// Solved residency, staging, cache, and context plan for a `strata` pack (`L189.A`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataFitPlan {
    /// Fit verdict (`Fits`, `FitsReduced`, or `DoesNotFit`).
    pub status: FitStatus,
    /// Selected execution residency mode (`ResidentFast` or `LowRamStream`).
    pub residency: ResolvedStrataResidency,
    /// Whether `latent_dense_q4.bin` (`true`) or `latent_dense_q8.bin` (`false`) is selected.
    pub use_q4_latent_dense: bool,
    /// Fitted maximum sequence context length in tokens.
    pub context_len: usize,
    /// Fitted prefill chunk size in tokens.
    pub prefill_chunk: usize,
    /// Bounded LRU cache capacity in bytes for `ple-fp8.gguf` n-gram rows.
    pub ple_cache_bytes: u64,
    /// Whether `output.weight` (`lm_head`) stays resident in RAM (or GPU VRAM) during `LowRamStream`.
    pub keep_lm_head_resident: bool,
    /// Whether `latent_dense_q{4,8}.bin` is pinned as a clean read-only `mmap` (`RssFile`) in
    /// `LowRamStream` (eliminates synchronous `D`/`U` `pread` stalls while keeping `RssAnon <= 1.2 GiB`).
    pub pin_latent_dense_mmap: bool,
    /// Device-local VRAM budget available for pinning hot `Q8_0`/`BF16` weights on GPU (`0` on low-RAM UMA).
    pub gpu_hot_weight_budget_bytes: u64,
    /// Estimated anonymous heap footprint (`RssAnon`) in bytes.
    pub estimated_rss_anon_bytes: u64,
    /// Estimated peak total resident footprint (`VmRSS`) in bytes.
    pub estimated_peak_rss_bytes: u64,
    /// Effective host/device memory budget in bytes used by the solver.
    pub effective_budget_bytes: u64,
}

const fn select_du_format(
    sizing: &StrataPackSizing,
    requested: StrataDuChoice,
    prefer_q4: bool,
) -> bool {
    let has_q8 = sizing.latent_dense_q8_bytes > 0;
    let has_q4 = sizing.latent_dense_q4_bytes > 0;
    match requested {
        StrataDuChoice::Q4 => has_q4 || !has_q8,
        StrataDuChoice::Q8 => {
            if has_q8 {
                false
            } else {
                has_q4
            }
        }
        StrataDuChoice::Auto => {
            if prefer_q4 {
                has_q4
            } else {
                !has_q8 && has_q4
            }
        }
    }
}

const fn resolve_host_available_bytes(profile: &DeviceProfile) -> u64 {
    if profile.memory.available_budget_bytes > 0 {
        profile.memory.available_budget_bytes
    } else {
        let reserve = default_host_reserve_bytes(profile.memory.total_ram_bytes);
        profile.memory.total_ram_bytes.saturating_sub(reserve)
    }
}

const fn min_u64(lhs: u64, rhs: u64) -> u64 {
    if lhs < rhs { lhs } else { rhs }
}

/// Clamps an explicit sharded Unified GPU hot-weight override to `budget_ceiling.min(STRATA_SHARD_UNIFIED_MAX_GPU_BYTES)`.
#[must_use]
pub const fn clamp_strata_unified_gpu_budget_override(
    override_bytes: u64,
    budget_ceiling: u64,
) -> u64 {
    min_u64(
        override_bytes,
        min_u64(budget_ceiling, STRATA_SHARD_UNIFIED_MAX_GPU_BYTES),
    )
}

/// Parses an explicit [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`] value (in MiB) into bytes clamped to
/// [`STRATA_SHARD_UNIFIED_MAX_GPU_BYTES`] (`4 GiB`).
///
/// # Errors
/// Returns an error string when `raw` is empty, negative, zero, non-integer, or overflows `u64` bytes.
pub fn parse_strata_unified_gpu_budget_override_mib(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "{STRATA_SHARD_GPU_BUDGET_MIB_ENV} must be a positive integer in MiB, got empty value"
        ));
    }
    if trimmed.starts_with(NEGATIVE_SIGN_PREFIX) {
        return Err(format!(
            "{STRATA_SHARD_GPU_BUDGET_MIB_ENV} must be a positive integer in MiB, got negative value '{trimmed}'"
        ));
    }
    if !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!(
            "{STRATA_SHARD_GPU_BUDGET_MIB_ENV} must be an unsigned integer in MiB, got '{trimmed}'"
        ));
    }
    let mib = trimmed.parse::<u64>().map_err(|err| {
        format!("{STRATA_SHARD_GPU_BUDGET_MIB_ENV} integer overflow for '{trimmed}': {err}")
    })?;
    if mib < STRATA_SHARD_GPU_BUDGET_MIN_MIB {
        return Err(format!(
            "{STRATA_SHARD_GPU_BUDGET_MIB_ENV} must be >= {STRATA_SHARD_GPU_BUDGET_MIN_MIB} MiB, got {mib}"
        ));
    }
    let raw_bytes = mib.checked_mul(MIB_BYTES).ok_or_else(|| {
        format!("{STRATA_SHARD_GPU_BUDGET_MIB_ENV} value '{trimmed}' overflows u64 bytes")
    })?;
    Ok(min_u64(raw_bytes, STRATA_SHARD_UNIFIED_MAX_GPU_BYTES))
}

/// Resolves [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`] using a caller-provided lookup closure.
///
/// # Errors
/// Fails loudly on non-UTF-8, zero, negative, empty, non-integer, or overflowing values.
pub fn resolve_strata_unified_gpu_budget_override_with_lookup<F>(
    lookup: F,
) -> Result<Option<u64>, String>
where
    F: FnOnce(&str) -> Result<String, std::env::VarError>,
{
    match lookup(STRATA_SHARD_GPU_BUDGET_MIB_ENV) {
        Ok(raw) => parse_strata_unified_gpu_budget_override_mib(&raw).map(Some),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(format!(
            "{STRATA_SHARD_GPU_BUDGET_MIB_ENV} contains invalid non-UTF-8 bytes"
        )),
    }
}

/// Reads and validates [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`] from the current process environment.
///
/// # Errors
/// Fails loudly when the environment variable is set to an invalid or non-UTF-8 value.
pub fn resolve_strata_unified_gpu_budget_override_from_env() -> Result<Option<u64>, String> {
    resolve_strata_unified_gpu_budget_override_with_lookup(|key| std::env::var(key))
}

/// Computes the Unified GPU hot-weight budget with an optional opt-in sharded override clamped to
/// `budget_ceiling.min(STRATA_SHARD_UNIFIED_MAX_GPU_BYTES)` and available headroom.
#[must_use]
pub const fn compute_unified_gpu_hot_budget_with_override(
    profile: &DeviceProfile,
    budget_ceiling: u64,
    base_peak_bytes: u64,
    gpu_budget_override_bytes: Option<u64>,
) -> u64 {
    if profile.memory.device_local_budget_bytes == 0 || base_peak_bytes >= budget_ceiling {
        return 0;
    }
    if let Some(override_bytes) = gpu_budget_override_bytes {
        let clamped = clamp_strata_unified_gpu_budget_override(override_bytes, budget_ceiling);
        let headroom = budget_ceiling.saturating_sub(base_peak_bytes);
        return min_u64(
            clamped,
            min_u64(profile.memory.device_local_budget_bytes, headroom),
        );
    }
    let use_small_cap = cfg!(target_arch = "wasm32")
        || profile.memory.total_ram_bytes <= STRATA_UNIFIED_SMALL_BUDGET_CEILING_BYTES;
    let raw_cap = if use_small_cap {
        min_u64(
            budget_ceiling.div_euclid(STRATA_UNIFIED_WASM_DIVISOR),
            STRATA_UNIFIED_WASM_MAX_GPU_BYTES,
        )
    } else {
        min_u64(
            budget_ceiling.div_euclid(STRATA_UNIFIED_NATIVE_DIVISOR),
            STRATA_UNIFIED_NATIVE_MAX_GPU_BYTES,
        )
    };
    let target_cap = min_u64(raw_cap, profile.memory.device_local_budget_bytes);
    if target_cap > 0 && base_peak_bytes.saturating_add(target_cap) <= budget_ceiling {
        return target_cap;
    }
    let [step_64m, step_32m, step_16m] = STRATA_UNIFIED_GPU_FALLBACK_STEPS;
    if step_64m <= target_cap && base_peak_bytes.saturating_add(step_64m) <= budget_ceiling {
        return step_64m;
    }
    if step_32m <= target_cap && base_peak_bytes.saturating_add(step_32m) <= budget_ceiling {
        return step_32m;
    }
    if step_16m <= target_cap && base_peak_bytes.saturating_add(step_16m) <= budget_ceiling {
        return step_16m;
    }
    0
}

impl StrataFitPlan {
    /// Solve the optimal residency mode, `D`/`U` format, PLE cache size, GPU hot-weight budget,
    /// and context length for `sizing` on `profile` (`L189.A`).
    #[must_use]
    pub fn solve(
        profile: &DeviceProfile,
        sizing: &StrataPackSizing,
        requested_context_len: usize,
        requested_mode: StrataResidencyMode,
        requested_du: StrataDuChoice,
        explicit_budget_bytes: Option<u64>,
    ) -> Self {
        Self::solve_with_unified_gpu_budget_override(
            profile,
            sizing,
            requested_context_len,
            requested_mode,
            requested_du,
            explicit_budget_bytes,
            None,
        )
    }

    /// Reads [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`] (failing loudly if malformed) and solves [`Self`].
    ///
    /// # Errors
    /// Returns an error string when [`STRATA_SHARD_GPU_BUDGET_MIB_ENV`] is set to an invalid value.
    pub fn solve_with_env_gpu_budget_override(
        profile: &DeviceProfile,
        sizing: &StrataPackSizing,
        requested_context_len: usize,
        requested_mode: StrataResidencyMode,
        requested_du: StrataDuChoice,
        explicit_budget_bytes: Option<u64>,
    ) -> Result<Self, String> {
        let override_bytes = resolve_strata_unified_gpu_budget_override_from_env()?;
        Ok(Self::solve_with_unified_gpu_budget_override(
            profile,
            sizing,
            requested_context_len,
            requested_mode,
            requested_du,
            explicit_budget_bytes,
            override_bytes,
        ))
    }

    /// Solves [`Self`] with an optional explicit sharded Unified GPU hot-weight override in bytes.
    #[must_use]
    pub fn solve_with_unified_gpu_budget_override(
        profile: &DeviceProfile,
        sizing: &StrataPackSizing,
        requested_context_len: usize,
        requested_mode: StrataResidencyMode,
        requested_du: StrataDuChoice,
        explicit_budget_bytes: Option<u64>,
        unified_gpu_budget_override_bytes: Option<u64>,
    ) -> Self {
        let host_avail = resolve_host_available_bytes(profile);
        let effective_budget = explicit_budget_bytes.map_or(host_avail, |cap| cap.min(host_avail));

        let du_q4_for_resident = select_du_format(sizing, requested_du, false);
        let resident_du_bytes = if du_q4_for_resident {
            sizing.latent_dense_q4_bytes
        } else {
            sizing.latent_dense_q8_bytes
        };
        let resident_weights = sizing
            .skeleton_bytes
            .saturating_add(resident_du_bytes)
            .saturating_add(sizing.experts_bytes);
        let ple_cache_resident = if sizing.ple_table_bytes > 0 {
            STRATA_PLE_CACHE_RESIDENT_BYTES
        } else {
            0
        };
        let resident_headroom = min_u64(
            STRATA_RESIDENT_HEADROOM_BYTES,
            effective_budget.div_euclid(STRATA_RESIDENT_HEADROOM_BUDGET_DIVISOR),
        );
        let min_resident_needed = resident_weights
            .saturating_add(sizing.session_state_bytes(STRATA_LOWRAM_DEFAULT_CONTEXT_LEN))
            .saturating_add(ple_cache_resident)
            .saturating_add(STRATA_RUNTIME_WORKSPACE_BYTES)
            .saturating_add(resident_headroom);

        let residency = match requested_mode {
            StrataResidencyMode::ResidentFast => ResolvedStrataResidency::ResidentFast,
            StrataResidencyMode::LowRamStream => ResolvedStrataResidency::LowRamStream,
            StrataResidencyMode::Auto => {
                if effective_budget >= min_resident_needed && sizing.skeleton_bytes > 0 {
                    ResolvedStrataResidency::ResidentFast
                } else {
                    ResolvedStrataResidency::LowRamStream
                }
            }
        };

        match residency {
            ResolvedStrataResidency::ResidentFast => Self::solve_resident(
                profile,
                sizing,
                requested_context_len,
                du_q4_for_resident,
                resident_weights,
                effective_budget,
                unified_gpu_budget_override_bytes,
            ),
            ResolvedStrataResidency::LowRamStream => Self::solve_low_ram(
                profile,
                sizing,
                requested_context_len,
                requested_du,
                effective_budget,
                explicit_budget_bytes,
                unified_gpu_budget_override_bytes,
            ),
        }
    }

    fn solve_resident(
        profile: &DeviceProfile,
        sizing: &StrataPackSizing,
        requested_context_len: usize,
        use_q4_du: bool,
        resident_weights: u64,
        effective_budget: u64,
        unified_gpu_budget_override_bytes: Option<u64>,
    ) -> Self {
        let target_ctx = if requested_context_len == 0 {
            STRATA_RESIDENT_DEFAULT_CONTEXT_LEN
        } else {
            requested_context_len.max(FIT_MIN_CONTEXT_LEN)
        };
        let ple_cache_bytes = if sizing.ple_table_bytes > 0 {
            STRATA_PLE_CACHE_RESIDENT_BYTES
        } else {
            0
        };
        let base_anon = ple_cache_bytes.saturating_add(STRATA_RUNTIME_WORKSPACE_BYTES);
        let discrete_gpu_budget = match profile.memory.architecture {
            MemoryArchitecture::Discrete => profile
                .memory
                .device_local_budget_bytes
                .saturating_sub(STRATA_GPU_VRAM_RESERVE_BYTES),
            MemoryArchitecture::Unified => 0,
        };
        let resolve_resident_gpu = |need_bytes: u64| -> (u64, u64, u64) {
            match profile.memory.architecture {
                MemoryArchitecture::Discrete => (discrete_gpu_budget, 0, need_bytes),
                MemoryArchitecture::Unified => {
                    let bounded = compute_unified_gpu_hot_budget_with_override(
                        profile,
                        effective_budget,
                        need_bytes,
                        unified_gpu_budget_override_bytes,
                    );
                    let headroom_uma = profile
                        .memory
                        .device_local_budget_bytes
                        .saturating_sub(STRATA_RESIDENT_HEADROOM_BYTES);
                    let cand = if headroom_uma > bounded
                        && need_bytes.saturating_add(headroom_uma) <= effective_budget
                    {
                        headroom_uma
                    } else {
                        bounded
                    };
                    (cand, cand, need_bytes.saturating_add(cand))
                }
            }
        };

        let full_need = resident_weights
            .saturating_add(base_anon)
            .saturating_add(sizing.session_state_bytes(target_ctx));
        if full_need <= effective_budget {
            let sess = sizing.session_state_bytes(target_ctx);
            let (gpu_budget, uma_extra, peak_rss) = resolve_resident_gpu(full_need);
            let prefill_chunk = if gpu_budget >= 2 * GIB_BYTES {
                DEFAULT_PREFILL_CHUNK
            } else {
                PREFILL_CHUNK_MEDIUM_VRAM
            };
            return Self {
                status: FitStatus::Fits,
                residency: ResolvedStrataResidency::ResidentFast,
                use_q4_latent_dense: use_q4_du,
                context_len: target_ctx,
                prefill_chunk,
                ple_cache_bytes,
                keep_lm_head_resident: true,
                pin_latent_dense_mmap: true,
                gpu_hot_weight_budget_bytes: gpu_budget,
                estimated_rss_anon_bytes: base_anon.saturating_add(sess).saturating_add(uma_extra),
                estimated_peak_rss_bytes: peak_rss,
                effective_budget_bytes: effective_budget,
            };
        }

        for &cand_ctx in &STRATA_CONTEXT_LADDER {
            if cand_ctx >= target_ctx {
                continue;
            }
            let sess = sizing.session_state_bytes(cand_ctx);
            let need = resident_weights
                .saturating_add(base_anon)
                .saturating_add(sess);
            if need <= effective_budget {
                let (gpu_budget, uma_extra, peak_rss) = resolve_resident_gpu(need);
                let prefill_chunk = if gpu_budget >= 2 * GIB_BYTES {
                    DEFAULT_PREFILL_CHUNK
                } else {
                    PREFILL_CHUNK_MEDIUM_VRAM
                };
                return Self {
                    status: FitStatus::FitsReduced {
                        from_context_len: target_ctx,
                        to_context_len: cand_ctx,
                        from_prefill_chunk: prefill_chunk,
                        to_prefill_chunk: prefill_chunk,
                        from_kv_precision: KvPrecision::Bf16,
                        to_kv_precision: KvPrecision::Bf16,
                        step_downs_applied: vec![format!(
                            "stepped context_len down from {target_ctx} to {cand_ctx} tokens"
                        )],
                    },
                    residency: ResolvedStrataResidency::ResidentFast,
                    use_q4_latent_dense: use_q4_du,
                    context_len: cand_ctx,
                    prefill_chunk,
                    ple_cache_bytes,
                    keep_lm_head_resident: true,
                    pin_latent_dense_mmap: true,
                    gpu_hot_weight_budget_bytes: gpu_budget,
                    estimated_rss_anon_bytes: base_anon
                        .saturating_add(sess)
                        .saturating_add(uma_extra),
                    estimated_peak_rss_bytes: peak_rss,
                    effective_budget_bytes: effective_budget,
                };
            }
        }

        let prefill_chunk = if discrete_gpu_budget >= 2 * GIB_BYTES {
            DEFAULT_PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_MEDIUM_VRAM
        };
        let floor_sess = sizing.session_state_bytes(FIT_MIN_CONTEXT_LEN);
        let floor_need = resident_weights
            .saturating_add(base_anon)
            .saturating_add(floor_sess);
        Self {
            status: FitStatus::DoesNotFit {
                shortfall_bytes: floor_need.saturating_sub(effective_budget),
                required_bytes: floor_need,
                available_bytes: effective_budget,
            },
            residency: ResolvedStrataResidency::ResidentFast,
            use_q4_latent_dense: use_q4_du,
            context_len: FIT_MIN_CONTEXT_LEN,
            prefill_chunk,
            ple_cache_bytes,
            keep_lm_head_resident: true,
            pin_latent_dense_mmap: true,
            gpu_hot_weight_budget_bytes: discrete_gpu_budget,
            estimated_rss_anon_bytes: base_anon.saturating_add(floor_sess),
            estimated_peak_rss_bytes: floor_need,
            effective_budget_bytes: effective_budget,
        }
    }

    fn solve_low_ram(
        profile: &DeviceProfile,
        sizing: &StrataPackSizing,
        requested_context_len: usize,
        requested_du: StrataDuChoice,
        effective_budget: u64,
        explicit_budget_bytes: Option<u64>,
        unified_gpu_budget_override_bytes: Option<u64>,
    ) -> Self {
        let host_avail = resolve_host_available_bytes(profile);
        let use_q4_du = select_du_format(sizing, requested_du, true);
        let capped_budget = match explicit_budget_bytes {
            Some(explicit) => effective_budget.min(explicit),
            None => effective_budget.min(STRATA_MOBILE_TARGET_VMRSS_CAP_BYTES),
        };
        let adaptive_du_cap = match explicit_budget_bytes {
            Some(explicit) => effective_budget.min(explicit),
            None if host_avail >= STRATA_ADAPTIVE_DU_MIN_AVAIL_BYTES => {
                effective_budget.min(STRATA_ADAPTIVE_MOBILE_VMRSS_CAP_BYTES)
            }
            None => capped_budget,
        };

        let du_file_bytes = if use_q4_du {
            sizing.latent_dense_q4_bytes
        } else {
            sizing.latent_dense_q8_bytes
        };
        let skeleton_staging =
            STRATA_DOUBLE_BUFFER_SLOTS.saturating_mul(sizing.max_layer_skeleton_bytes);
        let du_staging = sizing.single_layer_du_bytes(use_q4_du);
        let expert_staging = sizing.active_layer_experts_bytes();
        let streaming_base_no_du = skeleton_staging
            .saturating_add(expert_staging)
            .saturating_add(STRATA_LM_HEAD_STREAM_CHUNK_BYTES)
            .saturating_add(STRATA_PLE_CACHE_LOWRAM_BYTES)
            .saturating_add(STRATA_RUNTIME_WORKSPACE_BYTES);
        let streaming_base = streaming_base_no_du.saturating_add(du_staging);

        let target_ctx = if requested_context_len == 0 {
            STRATA_LOWRAM_DEFAULT_CONTEXT_LEN
        } else {
            requested_context_len.max(FIT_MIN_CONTEXT_LEN)
        };
        let prefill_chunk = PREFILL_CHUNK_CLASS_S_MID;

        // Choose largest fitting context <= target_ctx (preferring STRATA_LOWRAM_DEFAULT_CONTEXT_LEN on mobile).
        let mut candidates = vec![target_ctx];
        for &step in &STRATA_CONTEXT_LADDER {
            if step < target_ctx {
                candidates.push(step);
            }
        }

        for cand_ctx in candidates {
            let sess = sizing.session_state_bytes(cand_ctx);
            let anon_stream_head = streaming_base.saturating_add(sess);
            // Allow transient OS page-cache slack equal to one skeleton layer + expert staging.
            let page_cache_slack = sizing
                .max_layer_skeleton_bytes
                .saturating_add(expert_staging);
            let peak_stream_head = anon_stream_head.saturating_add(page_cache_slack);
            if peak_stream_head <= capped_budget {
                let anon_pinned = streaming_base_no_du.saturating_add(sess);
                let peak_pinned = anon_pinned
                    .saturating_add(page_cache_slack)
                    .saturating_add(du_file_bytes);
                let allow_large_du_pin = du_file_bytes < STRATA_LARGE_DU_ARCHIVE_BYTES
                    || (capped_budget >= STRATA_ADAPTIVE_DU_MIN_BUDGET_BYTES
                        && host_avail >= STRATA_ADAPTIVE_DU_MIN_AVAIL_BYTES);
                let pin_du_mmap = du_file_bytes > 0
                    && allow_large_du_pin
                    && peak_pinned.saturating_add(STRATA_PINNED_DU_HEADROOM_BYTES)
                        <= adaptive_du_cap;
                let reported_budget = if pin_du_mmap && peak_pinned > capped_budget {
                    adaptive_du_cap
                } else {
                    capped_budget
                };
                let (base_anon, base_peak) = if pin_du_mmap {
                    (anon_pinned, peak_pinned)
                } else {
                    (anon_stream_head, peak_stream_head)
                };
                // On Discrete GPUs, expose the full device-local VRAM budget (minus reserve) so spare VRAM
                // beyond `lm_head` holds per-layer `router`, `latent_dense` D/U, and `shared_expert` weights.
                // On Unified GPUs (`wasm32` WebGPU & Android `Mali-G710`), allocate a strictly bounded
                // hot-weight slice when `reported_budget` has headroom, accounting for it in `RssAnon`/`VmRSS`.
                let (gpu_budget, keep_lm_head, est_anon, est_peak) =
                    match profile.memory.architecture {
                        MemoryArchitecture::Discrete => {
                            let discrete_gpu = profile
                                .memory
                                .device_local_budget_bytes
                                .saturating_sub(STRATA_GPU_VRAM_RESERVE_BYTES);
                            let keep_lm = discrete_gpu
                                >= sizing
                                    .lm_head_bytes
                                    .saturating_add(STRATA_RESIDENT_LM_HEAD_MARGIN_BYTES);
                            (discrete_gpu, keep_lm, base_anon, base_peak)
                        }
                        MemoryArchitecture::Unified => {
                            let clean_lm_peak = base_peak
                                .saturating_sub(STRATA_LM_HEAD_STREAM_CHUNK_BYTES)
                                .saturating_add(sizing.lm_head_bytes);
                            let keep_lm = !cfg!(target_arch = "wasm32")
                                && sizing.lm_head_bytes > 0
                                && clean_lm_peak
                                    .saturating_add(STRATA_CLEAN_LM_HEAD_SAFETY_MARGIN_BYTES)
                                    <= reported_budget;
                            let (anon_after_lm, peak_after_lm) = if keep_lm {
                                (
                                    base_anon.saturating_sub(STRATA_LM_HEAD_STREAM_CHUNK_BYTES),
                                    clean_lm_peak,
                                )
                            } else {
                                (base_anon, base_peak)
                            };
                            let uma_gpu = compute_unified_gpu_hot_budget_with_override(
                                profile,
                                reported_budget,
                                peak_after_lm,
                                unified_gpu_budget_override_bytes,
                            );
                            (
                                uma_gpu,
                                keep_lm,
                                anon_after_lm.saturating_add(uma_gpu),
                                peak_after_lm.saturating_add(uma_gpu),
                            )
                        }
                    };
                let status = if cand_ctx == target_ctx {
                    FitStatus::Fits
                } else {
                    FitStatus::FitsReduced {
                        from_context_len: target_ctx,
                        to_context_len: cand_ctx,
                        from_prefill_chunk: prefill_chunk,
                        to_prefill_chunk: prefill_chunk,
                        from_kv_precision: KvPrecision::Bf16,
                        to_kv_precision: KvPrecision::Bf16,
                        step_downs_applied: vec![format!(
                            "low-RAM streaming stepped context_len down from {target_ctx} to {cand_ctx} tokens"
                        )],
                    }
                };
                return Self {
                    status,
                    residency: ResolvedStrataResidency::LowRamStream,
                    use_q4_latent_dense: use_q4_du,
                    context_len: cand_ctx,
                    prefill_chunk,
                    ple_cache_bytes: STRATA_PLE_CACHE_LOWRAM_BYTES,
                    keep_lm_head_resident: keep_lm_head,
                    pin_latent_dense_mmap: pin_du_mmap,
                    gpu_hot_weight_budget_bytes: gpu_budget,
                    estimated_rss_anon_bytes: est_anon,
                    estimated_peak_rss_bytes: est_peak,
                    effective_budget_bytes: reported_budget,
                };
            }
        }

        let floor_sess = sizing.session_state_bytes(FIT_MIN_CONTEXT_LEN);
        let floor_anon = streaming_base.saturating_add(floor_sess);
        let floor_peak = floor_anon
            .saturating_add(sizing.max_layer_skeleton_bytes)
            .saturating_add(expert_staging);
        Self {
            status: FitStatus::DoesNotFit {
                shortfall_bytes: floor_peak.saturating_sub(capped_budget),
                required_bytes: floor_peak,
                available_bytes: capped_budget,
            },
            residency: ResolvedStrataResidency::LowRamStream,
            use_q4_latent_dense: use_q4_du,
            context_len: FIT_MIN_CONTEXT_LEN,
            prefill_chunk,
            ple_cache_bytes: STRATA_PLE_CACHE_LOWRAM_BYTES,
            keep_lm_head_resident: false,
            pin_latent_dense_mmap: false,
            gpu_hot_weight_budget_bytes: 0,
            estimated_rss_anon_bytes: floor_anon,
            estimated_peak_rss_bytes: floor_peak,
            effective_budget_bytes: capped_budget,
        }
    }
}

#[cfg(test)]
mod tests;
