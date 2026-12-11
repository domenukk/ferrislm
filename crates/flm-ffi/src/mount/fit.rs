//! Device profiling and memory budget fit plan solver for local model mounting (`L111.A.2`, `L142.A.2`).

use std::{path::PathBuf, str::FromStr};

use flm_chat::ChatError;
use flm_common::memory_budget::{ExtraModel, FitPlan, FitStatus, FitTarget};

const FALLBACK_MIN_HOST_RAM_GIB: u64 = 16;
const DRAFT_MODEL_KV_BYTES_PER_TOKEN: u64 = 512;
const COEXIST_FRIENDLY_BUDGET_NUMERATOR: u64 = 3;
const COEXIST_FRIENDLY_BUDGET_DENOMINATOR: u64 = 4;

/// Merges per-checkpoint directory `[memory]` settings with live user `[memory]` settings.
///
/// Explicitly configured user fields (`Some(...)`) take precedence over directory defaults.
#[must_use]
pub(crate) fn merge_mount_memory_config(
    dir_config: &flm_config::MemoryConfig,
    user_config: &flm_config::MemoryConfig,
) -> flm_config::MemoryConfig {
    flm_config::MemoryConfig {
        mode: user_config.mode.or(dir_config.mode),
        max_total_bytes: user_config.max_total_bytes.or(dir_config.max_total_bytes),
        expert_cache_max_bytes: user_config
            .expert_cache_max_bytes
            .or(dir_config.expert_cache_max_bytes),
        expert_cache_fraction: user_config
            .expert_cache_fraction
            .or(dir_config.expert_cache_fraction),
        kv_cache_max_bytes: user_config
            .kv_cache_max_bytes
            .or(dir_config.kv_cache_max_bytes),
        host_reserve_bytes: user_config
            .host_reserve_bytes
            .or(dir_config.host_reserve_bytes),
        io_staging_bytes: user_config.io_staging_bytes.or(dir_config.io_staging_bytes),
        sessions: user_config.sessions.or(dir_config.sessions),
    }
}

/// Applies configured `[cpu]` runtime parameters (`threads`) prior to local model mount.
pub(crate) fn apply_mount_cpu_config(cpu_config: &flm_config::schema::CpuConfig) {
    if let Some(threads) = cpu_config.threads.filter(|&n| n > 0) {
        drop(flm_common::parallelism::reconfigure_global_cpu_thread_pool(
            threads,
        ));
    }
}

/// Applies a configured positive `[scheduling].quantum_tokens` slice size to `scheduling`,
/// preserving [`flm_runtime::LOCAL_INTERLEAVE_QUANTUM_TOKENS`] when `[scheduling].quantum_tokens`
/// is left at its default value so short foreground replies interleave promptly.
#[must_use]
pub(crate) fn apply_configured_quantum_tokens(
    scheduling: flm_runtime::Scheduling,
    configured_quantum_tokens: usize,
) -> flm_runtime::Scheduling {
    if configured_quantum_tokens == 0 {
        return scheduling;
    }
    let default_cfg_quantum = flm_config::SchedulingConfig::default().quantum_tokens;
    match scheduling {
        flm_runtime::Scheduling::Exclusive => flm_runtime::Scheduling::Exclusive,
        flm_runtime::Scheduling::RoundRobin { quantum_tokens }
            if quantum_tokens == flm_runtime::LOCAL_INTERLEAVE_QUANTUM_TOKENS
                && configured_quantum_tokens == default_cfg_quantum =>
        {
            scheduling
        }
        flm_runtime::Scheduling::RoundRobin { .. } => flm_runtime::Scheduling::RoundRobin {
            quantum_tokens: configured_quantum_tokens,
        },
        flm_runtime::Scheduling::ResidencyAffinity {
            min_jaccard,
            max_concurrent,
            ..
        } => flm_runtime::Scheduling::ResidencyAffinity {
            quantum_tokens: configured_quantum_tokens,
            min_jaccard,
            max_concurrent,
        },
    }
}

/// Computes a capped expert slot count when user `[memory]` caps bound an already-allocated pool.
#[must_use]
pub(crate) fn compute_capped_slot_count(
    pool_num_slots: usize,
    stride_bytes: usize,
    memory_config: &flm_config::MemoryConfig,
) -> Option<usize> {
    if pool_num_slots == 0 || stride_bytes == 0 {
        return None;
    }
    let expert_budget_bytes = if let Some(explicit_expert) = memory_config.expert_cache_max_bytes {
        let base = explicit_expert.as_bytes();
        match memory_config.max_total_bytes {
            Some(total) => base.min(total.as_bytes()),
            None => base,
        }
    } else {
        let total = memory_config.max_total_bytes?;
        memory_config
            .effective_expert_cache_fraction()
            .scale_bytes(total.as_bytes())
    };
    let Ok(stride_u64) = u64::try_from(stride_bytes) else {
        return (1 < pool_num_slots).then_some(1);
    };
    let Ok(raw_max_slots) = usize::try_from(expert_budget_bytes.div_euclid(stride_u64.max(1)))
    else {
        return None;
    };
    let max_slots = raw_max_slots.max(1);
    (max_slots < pool_num_slots).then_some(max_slots)
}

/// Applies `[memory]` coexistence mode, host reserve, and hard ceiling to a raw device budget.
#[must_use]
pub(crate) fn apply_memory_policy_to_budget(
    raw_device_budget: u64,
    total_ram_bytes: u64,
    unified_memory: bool,
    memory_config: &flm_config::MemoryConfig,
    ceiling_bytes: Option<u64>,
) -> u64 {
    let mut budget = raw_device_budget;
    let reserve_bytes = memory_config
        .host_reserve_bytes
        .map_or(0, flm_common::ByteSize::as_bytes);
    if unified_memory && reserve_bytes > 0 {
        budget = budget.saturating_sub(reserve_bytes);
    }
    if let Some(mode) = memory_config.mode {
        if unified_memory {
            let breakdown = flm_common::ReclaimableMemoryBreakdown::new(
                total_ram_bytes.max(raw_device_budget),
                budget,
                0,
                0,
            );
            budget = breakdown
                .compute_usable_pool(mode, reserve_bytes, ceiling_bytes)
                .min(budget);
        }
        if mode == flm_config::MemoryCoexistenceMode::CoexistFriendly {
            let scaled = budget.div_euclid(COEXIST_FRIENDLY_BUDGET_DENOMINATOR)
                * COEXIST_FRIENDLY_BUDGET_NUMERATOR
                + (budget.rem_euclid(COEXIST_FRIENDLY_BUDGET_DENOMINATOR))
                    .saturating_mul(COEXIST_FRIENDLY_BUDGET_NUMERATOR)
                    .div_euclid(COEXIST_FRIENDLY_BUDGET_DENOMINATOR);
            budget = budget.min(scaled);
        }
    }
    if let Some(ceiling) = ceiling_bytes {
        budget = budget.min(ceiling);
    }
    budget
}

/// Resolves the requested local context length, preferring `FLM_MAX_CONTEXT` over
/// `[backends.local].max_context`. Returns `(context_len, is_strict_env_override)`.
#[must_use]
pub(crate) fn resolve_mount_context_override(
    configured_max_context: Option<usize>,
) -> (Option<usize>, bool) {
    match std::env::var(flm_config::ENV_FLM_MAX_CONTEXT) {
        Ok(val) => match val.trim().parse::<usize>() {
            Ok(parsed) if parsed > 0 => return (Some(parsed), true),
            Ok(_zero) => {
                tracing::debug!("Ignoring non-positive FLM_MAX_CONTEXT=0 in mount");
            }
            Err(err) => tracing::debug!(error = %err, "Failed parsing FLM_MAX_CONTEXT in mount"),
        },
        Err(err) => tracing::trace!(error = %err, "FLM_MAX_CONTEXT not set in mount"),
    }
    match configured_max_context.filter(|&ctx| ctx > 0) {
        Some(cfg_ctx) => (Some(cfg_ctx), false),
        None => (None, false),
    }
}

pub(crate) fn parse_mount_memory_ceiling(memory_config: &flm_config::MemoryConfig) -> Option<u64> {
    if let Some(bs) = memory_config.max_total_bytes {
        return Some(bs.as_bytes());
    }
    let raw = match std::env::var(flm_config::ENV_FLM_MAX_RAM) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "FLM_MAX_RAM not set in mount");
            return None;
        }
    };
    match flm_config::ByteSize::from_str(raw.trim()) {
        Ok(bs) => Some(bs.as_bytes()),
        Err(err) => match raw.trim().parse::<u64>() {
            Ok(bytes) => Some(bytes),
            Err(parse_err) => {
                tracing::debug!(error = %err, raw_parse_error = %parse_err, "Failed parsing memory ceiling in mount");
                None
            }
        },
    }
}

pub(crate) fn build_mount_device_profile(
    context: &dyn gpu_compute::ComputeDevice,
    memory_config: &flm_config::MemoryConfig,
    model_spec: Option<&flm_common::ModelSpec>,
) -> flm_common::policy::DeviceProfile {
    let ceiling_bytes = parse_mount_memory_ceiling(memory_config);
    let mut caps = flm_common::host_capabilities(context);
    let suppress_swap_headroom = ceiling_bytes.is_some()
        || memory_config.mode == Some(flm_config::MemoryCoexistenceMode::CoexistFriendly);
    if !suppress_swap_headroom && let Some(spec) = model_spec {
        let mut min_shape = flm_common::SessionShape::from_memory_config(memory_config);
        min_shape.max_context_tokens = flm_common::memory_budget::FIT_MIN_CONTEXT_LEN;
        caps = caps.with_mmap_swap_headroom(spec, &min_shape);
    }
    let probed_total_ram = match flm_stream::read_mem_total_bytes() {
        Ok(total) => total.max(caps.device_memory_bytes),
        Err(err) => {
            tracing::debug!(error = %err, "Failed reading total host RAM in mount");
            caps.device_memory_bytes
                .max(FALLBACK_MIN_HOST_RAM_GIB * flm_common::policy::GIB_BYTES)
        }
    };
    // Live budgets (iOS, Android, discrete GPUs) already withhold
    // `flm_common::memory_budget::live_headroom_bytes` (the safety watermark on Android) in
    // `host_capabilities`; apply explicit user `[memory]` ceiling, reserve, and coexistence policy.
    let available_mem = apply_memory_policy_to_budget(
        caps.device_memory_bytes,
        probed_total_ram,
        caps.unified_memory,
        memory_config,
        ceiling_bytes,
    );
    let total_ram_bytes = probed_total_ram.max(available_mem);
    flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes,
            available_budget_bytes: available_mem,
            device_local_budget_bytes: available_mem,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: if caps.unified_memory {
                flm_common::policy::MemoryArchitecture::Unified
            } else {
                flm_common::policy::MemoryArchitecture::Discrete
            },
            reclaimable_breakdown: None,
        },
        storage: flm_common::policy::StorageProfile::default(),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits {
            max_storage_buffer_range: caps.max_storage_buffer_binding_size,
            ..flm_common::policy::DeviceLimits::default()
        },
        thermal: flm_common::policy::ThermalProfile::default(),
    }
}

fn resolve_mount_draft_model_path(
    speculative_config: &flm_config::schema::SpeculativeConfig,
) -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os(flm_config::ENV_FLM_MODEL_DRAFT).map(PathBuf::from)
        && !env_path.as_os_str().is_empty()
    {
        return Some(env_path);
    }
    speculative_config
        .draft_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn build_mount_fit_target(
    model_spec: &flm_common::ModelSpec,
    memory_config: &flm_config::MemoryConfig,
    configured_max_context: Option<usize>,
    speculative_config: &flm_config::schema::SpeculativeConfig,
) -> Result<(FitTarget, Option<usize>), ChatError> {
    let mut target = FitTarget::for_model(model_spec);
    let mut explicit_context = None;
    if let Some(sessions) = memory_config.sessions {
        target.active_sessions = sessions.max(1);
    }
    if let (Some(requested_ctx), is_strict_env) =
        resolve_mount_context_override(configured_max_context)
    {
        target.target_context_len = requested_ctx;
        if is_strict_env {
            target.min_context_len = requested_ctx;
            explicit_context = Some(requested_ctx);
        } else {
            target.min_context_len = target.min_context_len.min(requested_ctx);
        }
    }

    if let Some(draft_path) = resolve_mount_draft_model_path(speculative_config)
        && draft_path.exists()
    {
        let meta = std::fs::metadata(&draft_path).map_err(|e| ChatError::Internal {
            details: format!("Failed reading draft model metadata: {e}"),
        })?;
        target.extra_models.push(ExtraModel {
            weight_bytes: meta.len(),
            kv_bytes_per_token: DRAFT_MODEL_KV_BYTES_PER_TOKEN,
            shares_model: false,
        });
    }
    Ok((target, explicit_context))
}

/// Inputs governing [`solve_model_fit_plan`].
pub(crate) struct MountFitInputs<'a> {
    pub memory_config: &'a flm_config::MemoryConfig,
    pub configured_max_context: Option<usize>,
    pub speculative_config: &'a flm_config::schema::SpeculativeConfig,
    pub host_streamed_trunk: bool,
    pub allocated_expert_cache_bytes: Option<u64>,
}

/// Solve the mount [`FitPlan`].
///
/// `host_streamed_trunk` is `true` when the loader kept the non-expert trunk on storage and runs
/// it on CPU. Those weights are clean page-cache pages, not resident allocations, and live memory
/// was already probed after the load, so the plan must neither re-count them nor apply the
/// `mmap` swap headroom (which would otherwise crush context and prefill chunk to their floors);
/// it budgets [`flm_common::memory_budget::HOST_STREAMED_TRUNK_WORKING_SET_BYTES`] instead.
///
/// `allocated_expert_cache_bytes` is the expert slot pool the load already allocated; the plan
/// keeps it fixed instead of planning a hypothetical expert cache.
pub(crate) fn solve_model_fit_plan(
    model_spec: &flm_common::ModelSpec,
    context: &dyn gpu_compute::ComputeDevice,
    inputs: &MountFitInputs<'_>,
) -> Result<FitPlan, ChatError> {
    let headroom_spec = (!inputs.host_streamed_trunk).then_some(model_spec);
    let profile = build_mount_device_profile(context, inputs.memory_config, headroom_spec);
    let (mut target, explicit_context) = build_mount_fit_target(
        model_spec,
        inputs.memory_config,
        inputs.configured_max_context,
        inputs.speculative_config,
    )?;
    if inputs.host_streamed_trunk {
        target.resident_weight_bytes =
            flm_common::memory_budget::HOST_STREAMED_TRUNK_WORKING_SET_BYTES;
    }
    target.allocated_expert_cache_bytes = inputs.allocated_expert_cache_bytes;
    let mut fit_plan = FitPlan::solve(&profile, model_spec, &target);
    if target.allocated_expert_cache_bytes.is_some()
        && matches!(fit_plan.status, FitStatus::DoesNotFit { .. })
    {
        tracing::warn!(
            target: crate::names::TARGET_FLM_FFI,
            allocated_expert_cache_bytes = ?inputs.allocated_expert_cache_bytes,
            available_bytes = fit_plan.available_bytes,
            "Allocated expert slot pool leaves no room for the minimum context; planning without it"
        );
        target.allocated_expert_cache_bytes = None;
        fit_plan = FitPlan::solve(&profile, model_spec, &target);
    }

    let fit_status_label = match &fit_plan.status {
        FitStatus::Fits => "Fits".to_owned(),
        FitStatus::FitsReduced {
            step_downs_applied, ..
        } => {
            format!("FitsReduced ({})", step_downs_applied.join(", "))
        }
        FitStatus::DoesNotFit {
            shortfall_bytes, ..
        } => {
            format!("DoesNotFit (shortfall={shortfall_bytes} B)")
        }
    };
    let fit_summary = format!(
        "FitPlan: status={fit_status_label}, ctx={}, chunk={}, kv={:?}, planned={} B / avail={} B",
        fit_plan.context_len,
        fit_plan.prefill_chunk,
        fit_plan.kv_precision,
        fit_plan.total_planned_bytes,
        fit_plan.available_bytes
    );
    tracing::info!(target: crate::names::TARGET_FLM_FFI, "{fit_summary}");

    if let FitStatus::DoesNotFit {
        shortfall_bytes,
        required_bytes,
        available_bytes,
    } = fit_plan.status
    {
        return Err(ChatError::Internal {
            details: format!(
                "Model load refused: model does not fit available device memory budget (required={required_bytes} B, available={available_bytes} B, shortfall={shortfall_bytes} B); {fit_summary}"
            ),
        });
    }
    if let Some(exp_ctx) = explicit_context
        && fit_plan.context_len < exp_ctx
    {
        return Err(ChatError::Internal {
            details: format!(
                "Model load refused: explicit context length ({exp_ctx}) exceeds available device memory budget; {fit_summary}"
            ),
        });
    }
    Ok(fit_plan)
}

/// Minimum prefill chunk size (tokens) for in-memory CPU fallback execution.
pub(crate) const CPU_IN_MEMORY_PREFILL_CHUNK_MIN: usize = 64;
/// Maximum prefill chunk size (tokens) for in-memory CPU fallback execution.
pub(crate) const CPU_IN_MEMORY_PREFILL_CHUNK_MAX: usize = 128;
/// Maximum prefill chunk size (tokens) for resident/hybrid Android mobile GPU execution.
///
/// Bounding single Vulkan prefill submits on mobile GPUs keeps `SurfaceFlinger`
/// frames from stalling, streams granular prefill progress instead of sitting at `0%` for minutes,
/// and makes Stop cancellation responsive without changing storage-streamed trunk passes or
/// inflating tight-RAM `Class S` chunks (`16`/`32`) beyond budget.
pub(crate) const ANDROID_INTERACTIVE_GPU_PREFILL_CHUNK_MAX: usize = 256;

/// Execution mode determining runtime prefill chunk bounds for a mounted `InferenceEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillChunkExecutionKind {
    /// Non-expert trunk streamed from storage (each chunk costs a full weight pass; keep planned).
    HostStreamedTrunk,
    /// Resident CPU fallback path (uses cache-friendly `64..=128` token chunks).
    InMemoryCpu,
    /// Resident or hybrid mobile GPU path (upper-bounded at `256` tokens, never inflated).
    MobileInteractiveGpu,
    /// Desktop / discrete GPU path (keeps full planned chunk).
    DesktopGpu,
}

impl PrefillChunkExecutionKind {
    /// Classifies the active host mount into a [`PrefillChunkExecutionKind`].
    #[must_use]
    pub(crate) const fn for_mount(force_cpu: bool, host_streamed_trunk: bool) -> Self {
        if host_streamed_trunk {
            Self::HostStreamedTrunk
        } else if force_cpu {
            Self::InMemoryCpu
        } else if cfg!(target_os = "android") {
            Self::MobileInteractiveGpu
        } else {
            Self::DesktopGpu
        }
    }
}

/// Resolves the runtime prefill chunk size applied to a mounted `InferenceEngine`.
///
/// Storage-streamed trunks keep `planned_chunk`, in-memory CPU fallbacks clamp to `64..=128`,
/// and mobile interactive GPU mounts cap only the upper bound at `256` (preserving tight-RAM
/// `Class S` chunks such as `16` or `32` without upward inflation).
#[must_use]
pub(crate) fn resolve_effective_prefill_chunk(
    planned_chunk: usize,
    kind: PrefillChunkExecutionKind,
) -> usize {
    match kind {
        PrefillChunkExecutionKind::HostStreamedTrunk | PrefillChunkExecutionKind::DesktopGpu => {
            planned_chunk
        }
        PrefillChunkExecutionKind::InMemoryCpu => planned_chunk.clamp(
            CPU_IN_MEMORY_PREFILL_CHUNK_MIN,
            CPU_IN_MEMORY_PREFILL_CHUNK_MAX,
        ),
        PrefillChunkExecutionKind::MobileInteractiveGpu => {
            let capped = planned_chunk.clamp(1, ANDROID_INTERACTIVE_GPU_PREFILL_CHUNK_MAX);
            if capped < planned_chunk {
                tracing::info!(
                    target: crate::names::TARGET_FLM_FFI,
                    planned_chunk,
                    effective_chunk = capped,
                    "Capped Android interactive GPU prefill chunk for UI/cancel responsiveness"
                );
            }
            capped
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_memory_quantum_and_policy_helpers_respect_user_overrides() {
        let dir_cfg = flm_config::MemoryConfig {
            mode: Some(flm_config::MemoryCoexistenceMode::MaxPerformance),
            sessions: Some(2),
            ..flm_config::MemoryConfig::default()
        };
        let user_cfg = flm_config::MemoryConfig {
            mode: Some(flm_config::MemoryCoexistenceMode::CoexistFriendly),
            max_total_bytes: Some(flm_config::ByteSize::from_bytes(4 * flm_common::GIB)),
            ..flm_config::MemoryConfig::default()
        };
        let merged = merge_mount_memory_config(&dir_cfg, &user_cfg);
        assert_eq!(
            merged.mode,
            Some(flm_config::MemoryCoexistenceMode::CoexistFriendly)
        );
        assert_eq!(
            merged.max_total_bytes.map(flm_config::ByteSize::as_bytes),
            Some(4 * flm_common::GIB)
        );
        assert_eq!(merged.sessions, Some(2));

        let raw_budget = 8 * flm_common::GIB;
        let coexist_budget = apply_memory_policy_to_budget(
            raw_budget,
            16 * flm_common::GIB,
            true,
            &flm_config::MemoryConfig {
                mode: Some(flm_config::MemoryCoexistenceMode::CoexistFriendly),
                ..flm_config::MemoryConfig::default()
            },
            None,
        );
        assert_eq!(coexist_budget, 6 * flm_common::GIB);

        let capped_budget = apply_memory_policy_to_budget(
            raw_budget,
            16 * flm_common::GIB,
            false,
            &merged,
            merged.max_total_bytes.map(flm_config::ByteSize::as_bytes),
        );
        assert_eq!(capped_budget, 4 * flm_common::GIB);

        assert_eq!(
            compute_capped_slot_count(64, 128 * 1024 * 1024, &merged),
            Some(24)
        );

        let rr = flm_runtime::Scheduling::RoundRobin {
            quantum_tokens: flm_runtime::LOCAL_INTERLEAVE_QUANTUM_TOKENS,
        };
        assert_eq!(
            apply_configured_quantum_tokens(rr, 32),
            flm_runtime::Scheduling::RoundRobin { quantum_tokens: 32 }
        );
        assert_eq!(apply_configured_quantum_tokens(rr, 0), rr);
        assert_eq!(
            apply_configured_quantum_tokens(
                rr,
                flm_config::SchedulingConfig::default().quantum_tokens
            ),
            rr
        );

        if std::env::var_os(flm_config::ENV_FLM_MAX_CONTEXT).is_none() {
            assert_eq!(
                resolve_mount_context_override(Some(2048)),
                (Some(2048), false)
            );
            assert_eq!(resolve_mount_context_override(Some(0)), (None, false));
            assert_eq!(resolve_mount_context_override(None), (None, false));
        }
    }

    #[test]
    fn resolve_effective_prefill_chunk_caps_android_gpu_without_affecting_desktop_or_streamed() {
        assert_eq!(
            resolve_effective_prefill_chunk(2048, PrefillChunkExecutionKind::DesktopGpu),
            2048
        );
        assert_eq!(
            resolve_effective_prefill_chunk(2048, PrefillChunkExecutionKind::MobileInteractiveGpu),
            256
        );
        assert_eq!(
            resolve_effective_prefill_chunk(128, PrefillChunkExecutionKind::MobileInteractiveGpu),
            128
        );
        // Tight-RAM Class S chunks must NEVER be inflated above the planned budget.
        assert_eq!(
            resolve_effective_prefill_chunk(32, PrefillChunkExecutionKind::MobileInteractiveGpu),
            32
        );
        assert_eq!(
            resolve_effective_prefill_chunk(16, PrefillChunkExecutionKind::MobileInteractiveGpu),
            16
        );
        assert_eq!(
            resolve_effective_prefill_chunk(0, PrefillChunkExecutionKind::MobileInteractiveGpu),
            1
        );
        assert_eq!(
            resolve_effective_prefill_chunk(2048, PrefillChunkExecutionKind::HostStreamedTrunk),
            2048
        );
        assert_eq!(
            resolve_effective_prefill_chunk(2048, PrefillChunkExecutionKind::InMemoryCpu),
            128
        );
        assert_eq!(
            resolve_effective_prefill_chunk(16, PrefillChunkExecutionKind::InMemoryCpu),
            64
        );
    }
}
