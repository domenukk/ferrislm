//! Backend selection, context initialization, and engine loading for Flm CLI (`L140.A.3`, `L140.D.1`).

use std::{path::Path, str::FromStr, sync::Arc};

use flm_common::{GenerationConfig, Result, memory_budget::FitStatus};
use flm_engine::Engine;
use flm_model::loader::ActiveLayerMask;
use gpu_compute::{ComputeDevice, vulkan::Context};

const FILE_GENERATION_CONFIG_JSON: &str = "generation_config.json";

pub mod args;
pub mod device;
pub mod execution_plan;
pub mod fit_planner;
pub mod gguf;
pub mod model_dir_resolver;

pub use args::{
    DEFAULT_MAX_CPU_DEVICES, available_device_count, build_placement_plan, clear_placement_stages,
    init_placement_devices, last_placement_plan, last_placement_stages, record_last_placement_plan,
    record_placement_stages, validate_placement_devices,
};
pub use device::{
    FLAG_WGPU_TRUSTED_SHADERS, active_wgpu_shader_bounds_policy, apply_cli_kv_policy_overrides,
    cli_kv_precision_override, cli_sparse_kv_mode_override, cli_wgpu_trusted_shaders_override,
    init_wgpu_device, init_wgpu_device_with_policy, resolve_cli_wgpu_shader_bounds_policy,
    set_cli_kv_precision_override, set_cli_sparse_kv_mode_override,
    set_cli_wgpu_trusted_shaders_override,
};
pub use execution_plan::{build_device_profile, derive_execution_plan_for_engine};
pub use fit_planner::{
    CliFitOverrides, active_fit_overrides, apply_cli_fit_args_onto, compute_fit_plan_for_model,
    detect_cli_fit_overrides, last_load_context_len, last_load_fit_plan,
    last_load_fit_plan_summary, parse_memory_ceiling_str, record_last_fit_plan,
    resolve_draft_extra_model, seed_fit_overrides_from_config_and_env, set_cli_fit_overrides,
};
pub use model_dir_resolver::{
    ANDROID_LOCAL_SUBDIR, ANDROID_TMP_SUBDIR, ENV_ANDROID_DATA, ENV_EXTERNAL_STORAGE,
    ENV_FLM_MODELS_DIR, ERR_CONFIG_NOT_FOUND_PREFIX, FILE_ALIAS_MARKER, FILE_CONFIG_JSON,
    MODELS_SUBDIR, URI_PREFIX_HF, auto_pick_installed_model_dir, candidate_model_roots,
    ensure_or_pull_hf_model_dir, format_missing_model_config_error, resolve_model_dir,
    resolve_model_dir_in, resolve_named_model_in_roots, validate_not_unsupported_gguf,
};

/// Compute backend selection for inference execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendKind {
    /// Vulkan GPU compute backend.
    Vulkan,
    /// Host CPU compute backend.
    Cpu,
    /// WebGPU compute backend (`wgpu`), the same code path the browser build takes.
    Wgpu,
    /// Auto-detect best hardware accelerator (falling back to native SIMD CPU if only software rasterizers are found).
    Auto,
}

impl Default for BackendKind {
    #[cfg(windows)]
    fn default() -> Self {
        Self::Wgpu
    }

    #[cfg(target_vendor = "apple")]
    fn default() -> Self {
        if gpu_compute::vulkan::context::device::is_loader_available() {
            Self::Vulkan
        } else {
            Self::Wgpu
        }
    }

    #[cfg(all(not(windows), not(target_vendor = "apple")))]
    fn default() -> Self {
        Self::Vulkan
    }
}

impl FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            "wgpu" | "webgpu" => Ok(Self::Wgpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "Unknown backend '{other}', expected vulkan, cpu, wgpu, or auto"
            )),
        }
    }
}

impl BackendKind {
    /// Canonical lowercase identifier of the compute backend.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
            Self::Wgpu => "wgpu",
            Self::Auto => "auto",
        }
    }
}

/// Determines the [`BackendKind`] corresponding to a concrete [`ComputeDevice`].
#[must_use]
pub fn backend_kind_of(device: &dyn ComputeDevice) -> BackendKind {
    match flm_engine::device::backend_kind_of(device) {
        flm_engine::device::DeviceBackendKind::Vulkan => BackendKind::Vulkan,
        flm_engine::device::DeviceBackendKind::Wgpu => BackendKind::Wgpu,
        flm_engine::device::DeviceBackendKind::Cpu => BackendKind::Cpu,
    }
}

/// Initialize a compute context for the specified backend.
///
/// # Errors
/// Returns an error if context creation fails.
pub fn init_context(backend: BackendKind) -> Result<Arc<dyn ComputeDevice>> {
    match backend {
        BackendKind::Vulkan => {
            let ctx = Context::builder()
                .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
                .build()
                .map_err(|e| {
                    flm_common::Error::Compute(format!("Vulkan context creation failed: {e}"))
                })?;
            Ok(Arc::new(ctx))
        }
        BackendKind::Wgpu => init_wgpu_device(),
        BackendKind::Cpu => {
            flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Cpu)
        }
        BackendKind::Auto => device::init_auto_device(),
    }
}

/// The Vulkan context behind a neutral device handle, or `None` on any other backend.
#[must_use]
pub fn vulkan_context(device: &dyn ComputeDevice) -> Option<&Context> {
    device.as_any().downcast_ref::<Context>()
}

/// The speculative prerouter tier the given backend executes (`L188.B`).
///
/// Both `Vulkan` and `Wgpu` execute per-layer prerouter heads on-GPU and share the in-stream
/// `Tier3InlineVulkan` device tier; `Tier4CpuScalarReference` is reserved strictly for CPU-only
/// execution so `wgpu` never clears GPU-computed `next_predicted_experts`.
#[must_use]
pub const fn oracle_tier_for(backend: BackendKind) -> flm_engine::OracleTier {
    match backend {
        BackendKind::Vulkan | BackendKind::Wgpu => flm_engine::OracleTier::Tier3InlineVulkan,
        BackendKind::Cpu | BackendKind::Auto => flm_engine::OracleTier::Tier4CpuScalarReference,
    }
}

fn validate_fit_plan_against_overrides(
    fit_plan: &flm_common::memory_budget::FitPlan,
    fit_overrides: &CliFitOverrides,
) -> Result<()> {
    let fit_report = crate::cmd::doctor::format_doctor_fit_plan(fit_plan);
    tracing::debug!(
        status = ?fit_plan.status,
        context_len = fit_plan.context_len,
        prefill_chunk = fit_plan.prefill_chunk,
        "{fit_report}"
    );
    record_last_fit_plan(fit_plan.clone());
    if let FitStatus::DoesNotFit {
        shortfall_bytes,
        required_bytes,
        available_bytes,
    } = fit_plan.status
    {
        return Err(flm_common::Error::Config(format!(
            "Model load refused: model does not fit available device memory budget (required={required_bytes} B, available={available_bytes} B, shortfall={shortfall_bytes} B); {fit_report}"
        )));
    }
    if let Some(exp_ctx) = fit_overrides.explicit_context
        && fit_plan.context_len < exp_ctx
    {
        return Err(flm_common::Error::Config(format!(
            "Model load refused: explicit context length ({exp_ctx}) exceeds available device memory budget; {fit_report}"
        )));
    }
    if let Some(exp_batch) = fit_overrides.explicit_batch
        && fit_plan.prefill_chunk < exp_batch
    {
        return Err(flm_common::Error::Config(format!(
            "Model load refused: explicit batch size ({exp_batch}) exceeds available device memory budget; {fit_report}"
        )));
    }
    Ok(())
}

/// Reads the total transformer decoder layer count from `config.json` or a GGUF header without
/// opening or mapping any weight payload shards.
///
/// # Errors
/// Returns [`flm_common::Error`] if neither `config.json` nor a valid GGUF header can be parsed.
pub fn inspect_model_num_layers(model_dir: &Path, arch: Option<&str>) -> Result<usize> {
    if gguf::is_gguf_file(model_dir) {
        return gguf::inspect_gguf_num_layers(model_dir);
    }
    let resolved = resolve_model_dir(model_dir);
    validate_not_unsupported_gguf(model_dir, &resolved)?;
    if gguf::is_gguf_file(&resolved) {
        return gguf::inspect_gguf_num_layers(&resolved);
    }
    let config_path = resolved.join(FILE_CONFIG_JSON);
    if !config_path.is_file() {
        return Err(flm_common::Error::Config(
            format_missing_model_config_error(model_dir, &resolved),
        ));
    }
    let config_bytes = std::fs::read(&config_path)?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    let resolved_arch = flm_model::ArchRegistry::resolve(arch, &config_json)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    let spec = resolved_arch
        .spec(&config_json)
        .map_err(|err| flm_common::Error::Config(err.to_string()))?;
    Ok(spec.dims.num_hidden_layers)
}

/// Caps model context length to `max_context_len` prior to engine initialization.
///
/// Updates both `model.config.max_position_embeddings` and `model.spec().dims.max_position_embeddings`
/// (never inflating above the model's trained context window) before `Engine::with_stream_options`
/// derives GPU KV reserves and `SlotPool` capacity.
#[must_use]
pub fn cap_model_max_position_embeddings(
    mut model: flm_model::model::Model,
    max_context_len: usize,
) -> flm_model::model::Model {
    let capped = max_context_len.max(1);
    let effective_cfg = if model.config.max_position_embeddings > 0 {
        model.config.max_position_embeddings.min(capped)
    } else {
        capped
    };
    let mut updated_spec = model.spec().clone();
    let effective_spec = if updated_spec.dims.max_position_embeddings > 0 {
        updated_spec.dims.max_position_embeddings.min(capped)
    } else {
        capped
    };
    if model.config.max_position_embeddings == effective_cfg
        && updated_spec.dims.max_position_embeddings == effective_spec
    {
        return model;
    }
    model.config.max_position_embeddings = effective_cfg;
    updated_spec.dims.max_position_embeddings = effective_spec;
    model.with_spec(updated_spec)
}

fn derive_fitted_stream_options(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    caps: &flm_common::HostCapabilities,
    slots: Option<usize>,
    layer_mask: ActiveLayerMask,
) -> Result<(flm_stream::StreamOptions, usize, usize)> {
    let fit_overrides = active_fit_overrides();
    let remote_layers_override = match layer_mask {
        ActiveLayerMask::All => None,
        ActiveLayerMask::Range { .. } => {
            let total_layers = inspect_model_num_layers(model_dir, arch)?;
            let mask_remote =
                total_layers.saturating_sub(layer_mask.active_layer_count(total_layers));
            Some(fit_overrides.remote_layers.max(mask_remote))
        }
    };
    let (fit_plan, full_spec) =
        fit_planner::compute_fit_plan_for_model_with_caps_and_remote_layers(
            model_dir,
            arch,
            caps,
            (fit_overrides.explicit_context, fit_overrides.explicit_batch),
            fit_overrides.memory_ceiling.as_deref(),
            fit_overrides.draft_model.as_deref(),
            remote_layers_override,
        )?;
    validate_fit_plan_against_overrides(&fit_plan, &fit_overrides)?;
    let effective_context_len = fit_overrides
        .explicit_context
        .filter(|&ctx| ctx > 0)
        .map_or(fit_plan.context_len, |exp| fit_plan.context_len.min(exp))
        .max(1);
    let mut spec = execution_plan::scope_model_spec_for_layer_mask(&full_spec, layer_mask);
    if spec.dims.max_position_embeddings > 0 {
        spec.dims.max_position_embeddings =
            spec.dims.max_position_embeddings.min(effective_context_len);
    } else {
        spec.dims.max_position_embeddings = effective_context_len;
    }

    let mut mem_cfg = flm_engine::load_memory_config_from_dir(model_dir);
    if let Some(ref ceiling_raw) = fit_overrides.memory_ceiling
        && let Some(bytes) = parse_memory_ceiling_str(ceiling_raw)
    {
        mem_cfg.max_total_bytes = Some(flm_config::ByteSize::from_bytes(bytes));
    }
    if let Some(ref reserve_raw) = fit_overrides.leave_free_ram
        && let Some(bytes) = parse_memory_ceiling_str(reserve_raw)
    {
        mem_cfg.host_reserve_bytes = Some(flm_config::ByteSize::from_bytes(bytes));
    }
    if let Some(mode) = fit_overrides.memory_mode {
        mem_cfg.mode = Some(mode);
    }
    let mut shape = flm_common::SessionShape::from_memory_config(&mem_cfg);
    shape.max_context_tokens = effective_context_len;

    let live_total_ram = match flm_stream::read_mem_total_bytes() {
        Ok(total) => total.max(caps.device_memory_bytes),
        Err(err) => {
            tracing::debug!(error = %err, "read_mem_total_bytes unavailable; falling back to caps.device_memory_bytes");
            caps.device_memory_bytes
        }
    };
    let mut plan = flm_common::ExecutionPlan::derive_with_total_ram_and_kv_precision(
        &spec,
        caps,
        &shape,
        live_total_ram,
        fit_plan.kv_precision,
    )?;
    if !mem_cfg.is_empty() {
        let profile = build_device_profile(caps, live_total_ram, caps.device_memory_bytes);
        match flm_common::policy::plan_with_config(&profile, &spec, &shape, &mem_cfg) {
            Ok(policy) => {
                plan.slot_pool_size = policy.slots.count();
                plan.policy = policy;
            }
            Err(err) => {
                tracing::warn!("MemoryConfig override failed validation, using base plan: {err}");
            }
        }
    }
    if let Some(s) = slots {
        let target_slots = s.max(spec.min_slots());
        plan = plan.with_slot_pool_override(target_slots);
        if !spec.is_dense() && target_slots < spec.total_routed_experts() {
            plan.class = flm_common::ExecutionClass::StreamedMoe;
            let prefetch_depth = plan.prefetch_depth.max(2);
            plan.prefetch_depth = prefetch_depth;
            plan.policy.residency =
                flm_common::ResidencyPolicy::StreamedExperts(flm_common::StreamOptions {
                    slots: target_slots,
                    prefetch_depth,
                    ..flm_common::StreamOptions::baseline()
                });
        }
    }
    tracing::debug!(backend = backend.as_str(), "{}", plan.banner_summary());

    let mut stream_options = flm_stream::StreamOptions::from_execution_policy(&plan.policy);
    stream_options.set_dynamic_auto_slots(plan.slot_pool_size);
    if plan.class == flm_common::ExecutionClass::StreamedMoe {
        stream_options.mode = flm_stream::StreamMode::Verify;
    }
    if slots.is_some() {
        stream_options.set_explicit_slots(plan.slot_pool_size);
    }
    stream_options.prefetch_depth = plan.prefetch_depth;
    Ok((
        stream_options,
        effective_context_len,
        fit_plan.prefill_chunk,
    ))
}

fn configure_engine_backend_and_oracle(
    mut engine: Engine,
    backend: BackendKind,
    no_prerouter: bool,
    has_moe: bool,
) -> Result<Engine> {
    let is_software_rasterizer =
        flm_engine::device::is_software_rasterizer(engine.model.context.as_ref());
    if backend == BackendKind::Cpu || engine.model.context.name() == "cpu" {
        tracing::debug!("Configuring engine for CPU backend");
        engine = engine.with_force_cpu(true);
        engine.set_oracle(None);
        return Ok(engine);
    }
    if is_software_rasterizer {
        tracing::debug!(
            adapter = engine.model.context.name(),
            "Executing on GPU compute pipeline via driver emulation / software rasterizer"
        );
    }
    if no_prerouter || engine.is_fully_resident() {
        if engine.is_fully_resident() {
            tracing::debug!(
                slots = engine.stream_options.slots,
                "All experts resident in slot pool; speculative prerouter oracle bypassed"
            );
            engine.set_oracle(None);
        } else {
            tracing::debug!("Disabling speculative prerouter oracle");
            engine.disable_prerouter();
        }
    } else if has_moe {
        if engine.model.has_prerouter() {
            let resolved_backend = if matches!(backend, BackendKind::Auto) {
                backend_kind_of(engine.model.context.as_ref())
            } else {
                backend
            };
            let desired_tier = oracle_tier_for(resolved_backend);
            let keep_existing = engine.oracle().is_some_and(|existing| {
                !existing.is_empty()
                    && (existing.tier() == Some(desired_tier)
                        || (desired_tier.is_in_stream()
                            && existing
                                .tier()
                                .is_some_and(flm_engine::OracleTier::is_in_stream)))
            });
            if !keep_existing {
                engine = engine.with_oracle_tier(desired_tier, None)?;
            }
        } else {
            tracing::debug!(
                "No speculative prerouter weights found in model directory; running without prerouter oracle"
            );
            engine.set_oracle(None);
        }
    }
    Ok(engine)
}

/// Load an engine for inference from a model directory using the specified backend, optional arch, prerouter option, and optional LRU slots.
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or model loading fails.
pub fn load_engine_with_slots(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
) -> Result<Engine> {
    load_engine_with_slots_and_ondemand(model_dir, arch, backend, no_prerouter, slots, false)
}

/// Optional environment override selecting [`flm_engine::StreamedPrefillMode`] (`auto`,
/// `whole-layer`, or `ondemand`) when `--prefill-ondemand` is not explicitly passed (`L192.C`).
pub const ENV_STREAMED_PREFILL_MODE: &str = "FLM_STREAMED_PREFILL_MODE";

fn resolve_cli_streamed_prefill_mode(
    prefill_ondemand: bool,
) -> Result<flm_engine::StreamedPrefillMode> {
    if prefill_ondemand {
        return Ok(flm_engine::StreamedPrefillMode::OnDemand);
    }
    match std::env::var(ENV_STREAMED_PREFILL_MODE) {
        Ok(raw) if !raw.trim().is_empty() => raw.parse(),
        Ok(_) | Err(std::env::VarError::NotPresent) => Ok(flm_engine::StreamedPrefillMode::Auto),
        Err(err) => Err(flm_common::Error::Config(format!(
            "{ENV_STREAMED_PREFILL_MODE} is not valid UTF-8: {err}"
        ))),
    }
}

/// Load an engine for inference with optional `--prefill-ondemand` mode (`L188.F(1)`, `L192.C`).
///
/// When `prefill_ondemand` is `true`, selects [`flm_engine::StreamedPrefillMode::OnDemand`] and
/// disables eager bulk slot preload and startup page-cache warming. Otherwise defaults to
/// [`flm_engine::StreamedPrefillMode::Auto`] (or [`ENV_STREAMED_PREFILL_MODE`] when set).
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or model loading fails.
pub fn load_engine_with_slots_and_ondemand(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    prefill_ondemand: bool,
) -> Result<Engine> {
    load_engine_with_slots_ondemand_and_layer_mask(
        model_dir,
        arch,
        backend,
        no_prerouter,
        slots,
        prefill_ondemand,
        ActiveLayerMask::All,
    )
}

/// Load an engine for inference with optional `--prefill-ondemand` mode and sparse
/// [`ActiveLayerMask`], opening strictly the `.safetensors` shard files required by `layer_mask`.
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or required shard loading fails.
pub fn load_engine_with_slots_ondemand_and_layer_mask(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    prefill_ondemand: bool,
    layer_mask: ActiveLayerMask,
) -> Result<Engine> {
    let prefill_mode = resolve_cli_streamed_prefill_mode(prefill_ondemand)?;
    load_engine_with_slots_prefill_mode_and_layer_mask(
        model_dir,
        arch,
        backend,
        no_prerouter,
        slots,
        prefill_mode,
        layer_mask,
    )
}

/// Load an engine for inference configured with an explicit [`flm_engine::StreamedPrefillMode`] (`L192.C`).
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or model loading fails.
pub fn load_engine_with_slots_and_prefill_mode(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    prefill_mode: flm_engine::StreamedPrefillMode,
) -> Result<Engine> {
    load_engine_with_slots_prefill_mode_and_layer_mask(
        model_dir,
        arch,
        backend,
        no_prerouter,
        slots,
        prefill_mode,
        ActiveLayerMask::All,
    )
}

/// Load an engine configured with an explicit [`flm_engine::StreamedPrefillMode`] and sparse
/// [`ActiveLayerMask`] for distributed layer-range workers and head/coordinator nodes.
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or required shard loading fails.
pub fn load_engine_with_slots_prefill_mode_and_layer_mask(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    prefill_mode: flm_engine::StreamedPrefillMode,
    layer_mask: ActiveLayerMask,
) -> Result<Engine> {
    if gguf::is_gguf_file(model_dir) {
        return gguf::load_gguf_engine_with_options(
            model_dir,
            arch,
            backend,
            slots,
            prefill_mode,
            layer_mask,
        );
    }
    let requested_model_dir = model_dir;
    let resolved_model_dir = resolve_model_dir(requested_model_dir);
    let resolved_model_dir = ensure_or_pull_hf_model_dir(requested_model_dir, &resolved_model_dir);
    validate_not_unsupported_gguf(requested_model_dir, &resolved_model_dir)?;
    if gguf::is_gguf_file(&resolved_model_dir) {
        return gguf::load_gguf_engine_with_options(
            &resolved_model_dir,
            arch,
            backend,
            slots,
            prefill_mode,
            layer_mask,
        );
    }
    let model_dir = resolved_model_dir.as_path();
    let context = init_context(backend)?;
    let caps = flm_common::host_capabilities(context.as_ref());

    let config_path = model_dir.join(FILE_CONFIG_JSON);
    let mut stream_options =
        flm_stream::StreamOptions::from_core_options(&flm_common::StreamOptions::baseline());
    let mut fitted_context_len = None;
    let mut fitted_prefill_chunk = None;

    if config_path.exists() {
        let (opts, ctx_len, chunk) =
            derive_fitted_stream_options(model_dir, arch, backend, &caps, slots, layer_mask)?;
        stream_options = opts;
        fitted_context_len = Some(ctx_len);
        fitted_prefill_chunk = Some(chunk);
    } else if let Some(s) = slots {
        stream_options.set_explicit_slots(s);
    }
    if prefill_mode == flm_engine::StreamedPrefillMode::OnDemand {
        stream_options.prefill_whole_layer = false;
        stream_options.warm_on_start = false;
    }

    let mut engine = load_engine_from_resolved_dir(
        requested_model_dir,
        model_dir,
        arch,
        context,
        stream_options,
        layer_mask,
        fitted_context_len,
    )?;
    engine.set_streamed_prefill_mode(prefill_mode);

    if let Some(ctx_len) = fitted_context_len {
        let max_pages = ctx_len
            .div_ceil(flm_common::policy::DEFAULT_TOKENS_PER_PAGE)
            .max(1);
        engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
            max_pages,
            tokens_per_page: flm_common::policy::DEFAULT_TOKENS_PER_PAGE,
        };
    }
    if let Some(chunk_val) = fitted_prefill_chunk {
        engine.prefill_chunk_size = flm_engine::PrefillChunkSize::new(chunk_val)?;
    }
    let has_moe = engine
        .model
        .plans
        .iter()
        .any(|p| matches!(p.mlp, flm_common::MlpKind::Moe));

    tracing::debug!(
        ?backend,
        no_prerouter,
        ?slots,
        "load_engine_with_slots configuration"
    );

    apply_cli_kv_policy_overrides(&mut engine.policy);
    let engine = configure_engine_backend_and_oracle(engine, backend, no_prerouter, has_moe)?;
    tracing::debug!("Finished load_engine_with_slots");
    Ok(engine)
}

/// Load an engine for inference from a model directory using the specified backend, optional arch, and prerouter option.
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or model loading fails.
pub fn load_engine_with_options(
    model_dir: &Path,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
) -> Result<Engine> {
    load_engine_with_slots(model_dir, arch, backend, no_prerouter, None)
}

/// Load an engine for inference from a model directory using the specified backend and optional arch.
///
/// # Errors
/// Returns an error if context initialization fails, configuration cannot be read,
/// or model loading fails.
pub fn load_engine(model_dir: &Path, arch: Option<&str>, backend: BackendKind) -> Result<Engine> {
    load_engine_with_options(model_dir, arch, backend, false)
}

/// Load an engine for inference from a model directory with an existing compute context and optional arch.
///
/// # Errors
/// Returns an error if configuration cannot be read or model loading fails.
pub fn load_engine_with_context(
    model_dir: &Path,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
) -> Result<Engine> {
    let mut opts =
        flm_stream::StreamOptions::from_core_options(&flm_common::StreamOptions::baseline());
    opts.mode = flm_stream::StreamMode::Verify;
    opts.slot_sizing = flm_stream::SlotSizingPolicy::DefaultAuto;
    load_engine_with_context_and_stream_options(model_dir, arch, context, opts)
}

/// Load an engine for inference from a model directory with an existing compute context, optional arch, and custom streaming options.
///
/// # Errors
/// Returns an error if configuration cannot be read or model loading fails.
pub fn load_engine_with_context_and_stream_options(
    model_dir: &Path,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
    stream_options: flm_stream::StreamOptions,
) -> Result<Engine> {
    if gguf::is_gguf_file(model_dir) {
        return gguf::load_gguf_engine_with_context(model_dir, arch, context, stream_options);
    }
    let resolved_model_dir = resolve_model_dir(model_dir);
    let resolved_model_dir = ensure_or_pull_hf_model_dir(model_dir, &resolved_model_dir);
    validate_not_unsupported_gguf(model_dir, &resolved_model_dir)?;
    if gguf::is_gguf_file(&resolved_model_dir) {
        return gguf::load_gguf_engine_with_context(
            &resolved_model_dir,
            arch,
            context,
            stream_options,
        );
    }
    load_engine_from_resolved_dir(
        model_dir,
        resolved_model_dir.as_path(),
        arch,
        context,
        stream_options,
        ActiveLayerMask::All,
        active_fit_overrides().explicit_context.filter(|&c| c > 0),
    )
}

fn load_sparse_engine_from_dir(
    resolved_model_dir: &Path,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
    stream_options: flm_stream::StreamOptions,
    layer_mask: ActiveLayerMask,
    fitted_context_len: Option<usize>,
) -> Result<Engine> {
    let _bulk_load = flm_safetensors::BulkLoadPageCacheBypass::begin();
    flm_tokenizer::preload_template_sources_at_mount(resolved_model_dir);
    let gen_config_path = resolved_model_dir.join(FILE_GENERATION_CONFIG_JSON);
    let gen_config = if gen_config_path.try_exists()? {
        GenerationConfig::from_file(&gen_config_path)?
    } else {
        GenerationConfig::default()
    };
    let tokenizer = flm_tokenizer::load_tokenizer_from_dir(resolved_model_dir)?;
    let loaded_model = flm_model::loader::load_model_from_dir_with_arch_and_layer_mask(
        context,
        resolved_model_dir,
        arch,
        layer_mask,
    )?;
    let capped_model = match fitted_context_len {
        Some(ctx_len) => cap_model_max_position_embeddings(loaded_model, ctx_len),
        None => loaded_model,
    };
    Engine::with_stream_options(
        Arc::new(capped_model),
        tokenizer,
        gen_config,
        stream_options,
    )
}

fn load_engine_from_resolved_dir(
    requested_model_dir: &Path,
    resolved_model_dir: &Path,
    arch: Option<&str>,
    context: Arc<dyn ComputeDevice>,
    stream_options: flm_stream::StreamOptions,
    layer_mask: ActiveLayerMask,
    fitted_context_len: Option<usize>,
) -> Result<Engine> {
    let config_path = resolved_model_dir.join(FILE_CONFIG_JSON);
    if !config_path.exists() {
        return Err(flm_common::Error::Config(
            format_missing_model_config_error(requested_model_dir, resolved_model_dir),
        ));
    }

    if flm_safetensors::SafeTensors::has_weights_in_dir(resolved_model_dir) {
        load_sparse_engine_from_dir(
            resolved_model_dir,
            arch,
            context,
            stream_options,
            layer_mask,
            fitted_context_len,
        )
    } else {
        Err(flm_common::Error::Config(format!(
            "model.safetensors not found in {}",
            resolved_model_dir.display()
        )))
    }
}

/// Builds a shared [`flm_runtime::backend::LocalBackend`] and [`flm_common::ExecutionPlan`] from `engine`.
///
/// Configures optional cold-tier `spill_dir` and GPU weight preloading (`flm chat` / `flm agent` SSOT).
///
/// # Errors
/// Returns an error if deriving the execution plan, preloading GPU weights, or initializing `LocalBackend` fails.
pub fn build_local_runtime_backend_from_engine(
    engine: Engine,
    slots: Option<usize>,
    spill_dir: Option<std::path::PathBuf>,
    preload_gpu: bool,
) -> Result<(
    Arc<flm_runtime::backend::LocalBackend>,
    flm_common::ExecutionPlan,
)> {
    let plan = derive_execution_plan_for_engine(&engine, slots)?;
    if preload_gpu {
        engine.preload_gpu()?;
    }
    let planned_ctx = plan
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(plan.policy.kv_pages.tokens_per_page());
    let model_dir_opt = engine.model.model_dir().map(Path::to_path_buf);
    let mut options = flm_runtime::config::RuntimeOptions::from_plan(&plan);
    options.state_tiering.spill_dir = spill_dir;
    let mut local_backend =
        flm_runtime::backend::LocalBackend::from_engine(Arc::new(engine), options)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    if let Some(ref dir) = model_dir_opt {
        if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
            local_backend = local_backend.with_model_id(name);
        }
        let sampling_defaults = flm_common::ModelSamplingDefaults::from_model_dir(dir);
        local_backend = local_backend.with_model_sampling_defaults(sampling_defaults);
    }
    if planned_ctx > 0 {
        local_backend = local_backend.with_max_context_override(Some(planned_ctx));
    }
    Ok((Arc::new(local_backend), plan))
}

#[cfg(test)]
mod tests;
